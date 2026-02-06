# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

import cv2
import torch
from pathlib import Path
from PIL import Image

from ultralytics.data.augment import classify_transforms
from ultralytics.engine.predictor import BasePredictor
from ultralytics.engine.results import Results
from ultralytics.utils import DEFAULT_CFG, LOGGER, ops
from ultralytics.data import load_paired_inference_source


class ClassificationPredictor(BasePredictor):
    """A class extending the BasePredictor class for prediction based on a classification model.

    This predictor handles the specific requirements of classification models, including preprocessing images and
    postprocessing predictions to generate classification results.

    Attributes:
        args (dict): Configuration arguments for the predictor.

    Methods:
        preprocess: Convert input images to model-compatible format.
        postprocess: Process model predictions into Results objects.

    Examples:
        >>> from ultralytics.utils import ASSETS
        >>> from ultralytics.models.yolo.classify import ClassificationPredictor
        >>> args = dict(model="yolo26n-cls.pt", source=ASSETS)
        >>> predictor = ClassificationPredictor(overrides=args)
        >>> predictor.predict_cli()

    Notes:
        - Torchvision classification models can also be passed to the 'model' argument, i.e. model='resnet18'.
    """

    def __init__(self, cfg=DEFAULT_CFG, overrides=None, _callbacks=None):
        """Initialize the ClassificationPredictor with the specified configuration and set task to 'classify'.

        This constructor initializes a ClassificationPredictor instance, which extends BasePredictor for classification
        tasks. It ensures the task is set to 'classify' regardless of input configuration.

        Args:
            cfg (dict): Default configuration dictionary containing prediction settings.
            overrides (dict, optional): Configuration overrides that take precedence over cfg.
            _callbacks (list, optional): List of callback functions to be executed during prediction.
        """
        super().__init__(cfg, overrides, _callbacks)
        self.args.task = "classify"

    def setup_source(self, source):
        """Set up source and inference mode and classify transforms."""
        if getattr(self.model, "dual", False):
            source_a = self.args.source_a or (source[0] if isinstance(source, (list, tuple)) else None)
            source_b = self.args.source_b or (source[1] if isinstance(source, (list, tuple)) else None)
            if not source_a or not source_b:
                raise ValueError("Dual-branch classification requires source_a and source_b.")
            self.dataset = load_paired_inference_source(
                source_a=source_a,
                source_b=source_b,
                batch=self.args.batch,
                channels_a=getattr(self.model, "ch", 3),
                channels_b=getattr(self.model, "ch", 3),
            )
            self.source_type = self.dataset.source_type
            self.imgsz_a = self.args.imgsz_a or self.args.imgsz
            self.imgsz_b = self.args.imgsz_b or self.args.imgsz
            self.transforms_a = classify_transforms(self.imgsz_a)
            self.transforms_b = classify_transforms(self.imgsz_b)
            return

        super().setup_source(source)
        updated = (
            self.model.model.transforms.transforms[0].size != max(self.imgsz)
            if hasattr(self.model.model, "transforms") and hasattr(self.model.model.transforms.transforms[0], "size")
            else False
        )
        self.transforms = (
            classify_transforms(self.imgsz) if updated or not self.model.pt else self.model.model.transforms
        )

    def preprocess(self, img):
        """Convert input images to model-compatible tensor format with appropriate normalization."""
        if getattr(self.model, "dual", False):
            if not isinstance(img, torch.Tensor):
                imgs_a = torch.stack(
                    [self.transforms_a(Image.fromarray(cv2.cvtColor(im_a, cv2.COLOR_BGR2RGB))) for im_a, _ in img], dim=0
                )
                imgs_b = torch.stack(
                    [self.transforms_b(Image.fromarray(cv2.cvtColor(im_b, cv2.COLOR_BGR2RGB))) for _, im_b in img], dim=0
                )
            else:
                raise ValueError("Dual-branch preprocessing expects list of image pairs, not a tensor.")
            imgs_a = imgs_a.to(self.model.device)
            imgs_b = imgs_b.to(self.model.device)
            if self.model.fp16:
                imgs_a = imgs_a.half()
                imgs_b = imgs_b.half()
            else:
                imgs_a = imgs_a.float()
                imgs_b = imgs_b.float()
            return imgs_a, imgs_b

        if not isinstance(img, torch.Tensor):
            img = torch.stack(
                [self.transforms(Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))) for im in img], dim=0
            )
        img = (img if isinstance(img, torch.Tensor) else torch.from_numpy(img)).to(self.model.device)
        return img.half() if self.model.fp16 else img.float()  # Convert uint8 to fp16/32

    def postprocess(self, preds, img, orig_imgs):
        """Process predictions to return Results objects with classification probabilities.

        Args:
            preds (torch.Tensor): Raw predictions from the model.
            img (torch.Tensor): Input images after preprocessing.
            orig_imgs (list[np.ndarray] | torch.Tensor): Original images before preprocessing.

        Returns:
            (list[Results]): List of Results objects containing classification results for each image.
        """
        if getattr(self.model, "dual", False):
            orig_imgs = [pair[1] for pair in orig_imgs]
        elif not isinstance(orig_imgs, list):  # Input images are a torch.Tensor, not a list
            orig_imgs = ops.convert_torch2numpy_batch(orig_imgs)[..., ::-1]

        preds = preds[0] if isinstance(preds, (list, tuple)) else preds
        return [
            Results(orig_img, path=img_path, names=self.model.names, probs=pred)
            for pred, orig_img, img_path in zip(preds, orig_imgs, self.batch[0])
        ]

    def stream_inference(self, source=None, model=None, *args, **kwargs):
        """Run dual-branch inference when required."""
        if not getattr(self.model, "dual", False):
            return super().stream_inference(source, model, *args, **kwargs)

        if self.args.verbose:
            LOGGER.info("")
        if not self.model:
            self.setup_model(model)

        with self._lock:
            self.setup_source(source if source is not None else (self.args.source_a, self.args.source_b))
            if self.args.save or self.args.save_txt:
                (self.save_dir / "labels" if self.args.save_txt else self.save_dir).mkdir(parents=True, exist_ok=True)

            if not self.done_warmup:
                self.model.warmup(
                    imgsz=(
                        (self.dataset.bs, self.model.ch, self.imgsz_a, self.imgsz_a),
                        (self.dataset.bs, self.model.ch, self.imgsz_b, self.imgsz_b),
                    )
                )
                self.done_warmup = True

            self.seen, self.windows, self.batch = 0, [], None
            profilers = (
                ops.Profile(device=self.device),
                ops.Profile(device=self.device),
                ops.Profile(device=self.device),
            )
            self.run_callbacks("on_predict_start")
            for batch in self.dataset:
                self.batch = batch
                self.run_callbacks("on_predict_batch_start")
                paths, im0s, s = self.batch

                with profilers[0]:
                    im = self.preprocess(im0s)

                with profilers[1]:
                    preds = self.inference(im, *args, **kwargs)
                    if self.args.embed:
                        yield from [preds] if isinstance(preds, torch.Tensor) else preds
                        continue

                with profilers[2]:
                    self.results = self.postprocess(preds, im, im0s)
                self.run_callbacks("on_predict_postprocess_end")

                n = len(im0s)
                for i in range(n):
                    self.seen += 1
                    if self.args.verbose or self.args.save or self.args.save_txt or self.args.show:
                        p = paths[i]
                        im_a = im[0][i] if isinstance(im, tuple) else im[i]
                        s[i] += self.write_results(i, Path(p[0] if isinstance(p, tuple) else p), im_a, s)
                    if self.args.save or self.args.save_txt or self.args.save_crop or self.args.show:
                        self.show(save=self.args.save, image=self.results[i].plot(), path=paths[i][0])

                self.run_callbacks("on_predict_batch_end")
                yield from self.results

            if self.args.show:
                cv2.destroyAllWindows()
            self.run_callbacks("on_predict_end")
