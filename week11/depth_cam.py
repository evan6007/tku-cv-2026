# 第 11 週：接鏡頭即時深度估計（Windows／Mac）
# 左邊相機畫面，右邊模型猜的深度（越亮越近），中間白圈是那一點幾公尺；按 q 關掉。
#
# 準備：pip install torch opencv-python numpy
# 模型：筆記本第 13 段會存 my_depth.pt，放在這個檔案同一個資料夾。
# 執行：python depth_cam.py                     （預設鏡頭 0、my_depth.pt）
#       python depth_cam.py --cam 1             （換第二個鏡頭）
#       python depth_cam.py --image room.jpg    （沒有鏡頭：用一張照片）
# Mac 第一次會問能不能用相機：系統設定 → 隱私權與安全性 → 相機，打開 Terminal（或 VS Code）。
import argparse, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def dconv(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                         nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class DepthUNet(nn.Module):                                      # 和筆記本第 5 段一樣
    def __init__(self, w, logmean):
        super().__init__()
        c = [w, 2 * w, 4 * w, 8 * w, 16 * w]
        self.logmean = logmean
        self.register_buffer('mean', torch.zeros(1, 3, 1, 1)); self.register_buffer('std', torch.ones(1, 3, 1, 1))
        self.down = nn.ModuleList([dconv(3, c[0])] + [dconv(c[k - 1], c[k]) for k in range(1, 5)])
        self.up = nn.ModuleList([nn.Conv2d(c[k + 1], c[k], 1) for k in (3, 2, 1, 0)])
        self.dec = nn.ModuleList([dconv(2 * c[k], c[k]) for k in (3, 2, 1, 0)])
        self.out = nn.Conv2d(c[0], 1, 1)

    def forward(self, x):
        x = (x - self.mean) / self.std
        feats = []
        for k, d in enumerate(self.down):
            if k > 0: x = F.max_pool2d(x, 2)
            x = d(x); feats.append(x)
        x = feats.pop()
        for up, dec in zip(self.up, self.dec):
            skip = feats.pop()
            x = up(F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False))
            x = dec(torch.cat([skip, x], 1))
        return self.out(x)[:, 0] + self.logmean


CAM = 0                                                          # 有好幾個鏡頭就改 1、2
LO, HI = 0.5, 6.0                                                # 顏色範圍（公尺）

def colorize(d):                                                 # 深度 → 彩色，近的亮、遠的暗
    import cv2
    v = np.clip((HI - d) / (HI - LO), 0, 1)
    return cv2.applyColorMap((v * 255).astype(np.uint8), cv2.COLORMAP_MAGMA)

def depth_frame(model, device, frame):                           # 一張相機畫面 → (裁好的畫面, 深度 96×128 公尺)
    import cv2
    h, w = frame.shape[:2]                                       # 裁成 4:3
    if w * 3 > h * 4: nw = h * 4 // 3; frame = frame[:, (w - nw) // 2:(w - nw) // 2 + nw]
    else: nh = w * 3 // 4; frame = frame[(h - nh) // 2:(h - nh) // 2 + nh]
    small = cv2.resize(frame, (128, 96), interpolation=cv2.INTER_AREA)[:, :, ::-1].copy()    # BGR → RGB，128×96
    with torch.no_grad():
        d = model(torch.from_numpy(small).permute(2, 0, 1)[None].to(device).float().div(255)).exp()[0].cpu().numpy()
    return frame, d

def side_by_side(frame, d, fps=None):                            # 左：相機，右：深度＋色條＋中心點幾公尺
    import cv2
    left = cv2.resize(frame, (640, 480))
    right = colorize(cv2.resize(d, (640, 480), interpolation=cv2.INTER_LINEAR))
    right[464:] = colorize(np.linspace(LO, HI, 640)[None].repeat(16, 0))               # 下面的色條：左近右遠
    cv2.putText(right, f'{LO} m', (6, 456), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(right, f'{HI} m', (580, 456), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.circle(right, (320, 240), 8, (255, 255, 255), 2)
    cv2.putText(right, f'{d[48, 64]:.2f} m', (334, 236), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    if fps: cv2.putText(left, f'{fps:.0f} fps', (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    return np.hstack([left, right])

def run_camera(model, device):
    import sys, cv2
    cap = cv2.VideoCapture(CAM, cv2.CAP_DSHOW if sys.platform.startswith('win') else cv2.CAP_ANY)
    if not cap.isOpened(): print('打不開鏡頭：換 CAM = 1，或檢查相機權限'); return
    model.eval(); t0, n = time.time(), 0
    while True:
        ok, frame = cap.read()
        if not ok: print('讀不到畫面'); break
        frame, d = depth_frame(model, device, cv2.flip(frame, 1))  # 鏡像，像照鏡子
        n += 1
        cv2.imshow('camera | depth   (q: quit)', side_by_side(frame, d, n / (time.time() - t0)))
        if cv2.waitKey(1) & 0xFF == ord('q'): break
    cap.release(); cv2.destroyAllWindows(); cv2.waitKey(1)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', default=str(Path(__file__).with_name('my_depth.pt')))
    ap.add_argument('--cam', type=int, default=0)
    ap.add_argument('--image', default='')
    ap.add_argument('--shot', default='', help='存一張畫面就結束（測試用）')
    a = ap.parse_args()
    if torch.cuda.is_available(): device = 'cuda'
    elif torch.backends.mps.is_available(): device = 'mps'
    else: device = 'cpu'
    ck = torch.load(a.weights, map_location='cpu')
    model = DepthUNet(ck['width'], ck['logmean']); model.load_state_dict(ck['state']); model.to(device).eval()
    print('模型', a.weights, '｜寬度', ck['width'], '｜', device)
    import cv2
    if a.image:
        frame, d = depth_frame(model, device, cv2.imread(a.image))
        view = side_by_side(frame, d)
        if a.shot: cv2.imwrite(a.shot, view); print('存了', a.shot)
        else: cv2.imshow('photo | depth   (any key: quit)', view); cv2.waitKey(0); cv2.destroyAllWindows()
    else:
        CAM = a.cam
        run_camera(model, device)
