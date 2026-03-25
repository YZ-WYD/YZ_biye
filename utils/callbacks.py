import os

#  1. 屏蔽所有警告
os.environ['GDAL_DISABLE_RETRIEVAL'] = 'YES'  # 关闭 GDAL 控制台提示
import warnings, sys, shutil, scipy.signal, numpy as np, matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from osgeo import gdal
from PIL import Image
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter
import torch, torch.nn.functional as F, cv2

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
matplotlib.rcParams['axes.unicode_minus'] = False  # 消除字体缺失警告

# -------------- 依赖本仓库工具 --------------
from utils.utils import cvtColor, preprocess_input, resize_image
from utils.utils_metrics import compute_mIoU


# ===================================================================
#  LossHistory：记录损失并绘图
# ===================================================================
class LossHistory:
    def __init__(self, log_dir, model, input_shape, in_channels=3):
        self.log_dir = log_dir
        self.losses = []
        self.val_loss = []
        self.in_channels = in_channels
        os.makedirs(self.log_dir, exist_ok=True)
        self.writer = SummaryWriter(self.log_dir)

        try:
            dummy = torch.randn(2, self.in_channels, input_shape[0], input_shape[1])
            self.writer.add_graph(model, dummy)
        except Exception as e:
            pass

    def append_loss(self, epoch, loss, val_loss):
        self.losses.append(loss)
        self.val_loss.append(val_loss)
        with open(os.path.join(self.log_dir, "epoch_loss.txt"), 'a') as f:
            f.write(f"{epoch},{loss:.6f}\n")
        with open(os.path.join(self.log_dir, "epoch_val_loss.txt"), 'a') as f:
            f.write(f"{epoch},{val_loss:.6f}\n")
        self.writer.add_scalar('Train/Loss', loss, epoch)
        self.writer.add_scalar('Val/Loss', val_loss, epoch)
        self.loss_plot()

    def loss_plot(self):
        if len(self.losses) < 2:
            return
        plt.figure(figsize=(10, 6))
        plt.plot(self.losses, 'r-', linewidth=2, label='Train Loss')
        plt.plot(self.val_loss, 'orange', linewidth=2, label='Val Loss')
        if len(self.losses) >= 7:
            try:
                win = min(15, len(self.losses) // 2 * 2 + 1)
                plt.plot(scipy.signal.savgol_filter(self.losses, win, 3),
                         'g--', linewidth=2, label='Smooth Train')
                plt.plot(scipy.signal.savgol_filter(self.val_loss, win, 3),
                         'brown', linestyle='--', linewidth=2, label='Smooth Val')
            except Exception:
                pass
        plt.grid(True, alpha=0.3)
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Training & Validation Loss')
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(self.log_dir, "epoch_loss.png"), dpi=300)
        plt.close()


# ===================================================================
#  EvalCallback：评估 mIoU 并保存最佳权重
# ===================================================================
class EvalCallback:
    def __init__(self, net, input_shape, num_classes, image_ids, dataset_path,
                 log_dir, cuda, miou_out_path=".temp_miou_out",
                 eval_flag=True, period=1, in_channels=3):
        super().__init__()
        self.net = net
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.image_ids = [img_id.split()[0] for img_id in image_ids if img_id.strip()]
        self.dataset_path = dataset_path
        self.log_dir = log_dir
        self.cuda = cuda
        self.miou_out_path = miou_out_path
        self.eval_flag = eval_flag
        self.period = period
        self.in_channels = in_channels
        self.mious = [0.0]
        self.epoches = [0]

        self.best_miou = 0.0

        os.makedirs(self.log_dir, exist_ok=True)
        with open(os.path.join(self.log_dir, "epoch_miou.txt"), 'w') as f:
            f.write("epoch,miou(%)\n0,0.00\n")

    def read_tif_with_gdal(self, tif_path):
        dataset = gdal.Open(tif_path)
        if dataset is None:
            raise ValueError(f"GDAL打开失败：{tif_path}")
        try:
            w, h, c = dataset.RasterXSize, dataset.RasterYSize, dataset.RasterCount
            bands = [dataset.GetRasterBand(i + 1).ReadAsArray() for i in range(c)]
            img = np.stack(bands, axis=-1)
            geo = dataset.GetGeoTransform()
            proj = dataset.GetProjection()
            return img, geo, proj
        finally:
            dataset.FlushCache()
            del dataset

    def save_tif_with_gdal(self, save_path, pred_label, geo_transform, projection):
        height, width = pred_label.shape
        driver = gdal.GetDriverByName("GTiff")
        dataset = driver.Create(save_path, width, height, 1, gdal.GDT_Byte)
        try:
            dataset.SetGeoTransform(geo_transform)
            dataset.SetProjection(projection)
            band = dataset.GetRasterBand(1)
            band.WriteArray(pred_label)
            band.FlushCache()
        finally:
            dataset.FlushCache()
            del dataset

    def get_miou_png(self, image_data, geo_transform, projection):
        original_h, original_w = image_data.shape[:2]
        img_resized, nw, nh = resize_image(image_data, (self.input_shape[1], self.input_shape[0]))
        image = np.expand_dims(
            np.transpose(preprocess_input(np.array(img_resized, np.float32)), (2, 0, 1)), 0)

        with torch.no_grad():
            images = torch.from_numpy(image).float()
            if self.cuda and torch.cuda.is_available():
                images = images.cuda()
            pr = self.net(images)[0]
            pr = F.softmax(pr.permute(1, 2, 0), dim=-1).cpu().numpy()
            pr = pr[int((self.input_shape[0] - nh) // 2): int((self.input_shape[0] - nh) // 2 + nh),
                 int((self.input_shape[1] - nw) // 2): int((self.input_shape[1] - nw) // 2 + nw)]
            pr = cv2.resize(pr, (original_w, original_h), interpolation=cv2.INTER_LINEAR)
            pred_label = pr.argmax(axis=-1).astype(np.uint8)

        return pred_label, geo_transform, projection

    def on_epoch_end(self, epoch, model_eval):
        if not self.eval_flag or epoch % self.period != 0:
            return

        # 【修改】打印简单的开始提示
        print(f"Start Eval (Epoch {epoch})...")

        self.net = model_eval
        self.net.eval()

        gt_dir = os.path.join(self.dataset_path, "VOC2007/SegmentationClass_TIF/")
        pred_dir = os.path.join(self.miou_out_path, "detection-results")
        try:
            if os.path.exists(self.miou_out_path):
                shutil.rmtree(self.miou_out_path)
            os.makedirs(pred_dir, exist_ok=True)

            # 【修改】移除了 tqdm 进度条，静默生成
            for image_id in self.image_ids:
                tif_path = os.path.join(self.dataset_path, "VOC2007/TIFFImages", f"{image_id}.tif")
                img, geo, proj = self.read_tif_with_gdal(tif_path)
                pred, geo, proj = self.get_miou_png(img, geo, proj)
                self.save_tif_with_gdal(os.path.join(pred_dir, f"{image_id}.tif"), pred, geo, proj)

            # 【修改】修复了返回值 unpack 错误，只接收 2 个值
            IoUs, PA_Recall = compute_mIoU(
                gt_dir, pred_dir, self.image_ids, self.num_classes, name_classes=None)

            temp_miou = np.nanmean(IoUs) * 100
            self.mious.append(temp_miou)
            self.epoches.append(epoch)

            with open(os.path.join(self.log_dir, "epoch_miou.txt"), 'a') as f:
                f.write(f"{epoch},{temp_miou:.2f}\n")

            # 保存最佳权重
            if temp_miou > self.best_miou:
                self.best_miou = temp_miou
                save_path = os.path.join(self.log_dir, "best_miou_weights.pth")
                torch.save(model_eval.state_dict(), save_path)
                print(f"[Save] New Best mIoU: {temp_miou:.2f}% -> {save_path}")

            self.plot_miou_curve()
        except Exception as e:
            print(f"\nEpoch {epoch} Eval Failed: {str(e)}")
            import traceback
            traceback.print_exc()
        finally:
            if os.path.exists(self.miou_out_path):
                shutil.rmtree(self.miou_out_path)
            self.net.train()

    def plot_miou_curve(self):
        plt.figure(figsize=(10, 6))
        plt.plot(self.epoches, self.mious, 'b-', linewidth=2, marker='o', markersize=4,
                 label=f'MIoU (Best: {self.best_miou:.2f}%)')
        plt.grid(True, alpha=0.3)
        plt.xlabel('Epoch')
        plt.ylabel('mIoU (%)')
        plt.title('Mean IoU Curve')
        plt.legend()
        plt.ylim(0, 100)
        plt.tight_layout()
        save_path = os.path.join(self.log_dir, "epoch_miou.png")
        plt.savefig(save_path, dpi=300)
        plt.close()