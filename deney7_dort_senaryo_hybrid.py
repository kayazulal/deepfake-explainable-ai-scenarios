# ============================================================
# DENEME 7: 4 Senaryo - Hibrit Yaklaşım
# Kocaeli Üniversitesi - Lisans Bitirme Projesi
# Öğrenci: Zülal KAYA
# Danışman: Doç. Dr. Alp ERTÜRK
# ============================================================
#
# Deneme 6'da overfitting azaltıldı.
# Bu denemede modelin HANGI görsel bilgiyi kullandığı test edildi.
# 4 farklı girdi senaryosu karşılaştırıldı.
#
# ÖNEMLI NOT: Bu denemede eğitim ÇERÇEVE tabanlı, test VİDEO
# tabanlı (majority voting) yapılmıştır. Bu metodolojik bir
# tutarsızlık içermektedir. Deneme 8'de bu sorun giderilmiştir.
# ============================================================

# ──────────────────────────────────────────────────────────
# HÜCRE 1 - Drive Bağla
# ──────────────────────────────────────────────────────────
from google.colab import drive
drive.mount('/content/drive')

# ──────────────────────────────────────────────────────────
# HÜCRE 2 - Kütüphaneler
# ──────────────────────────────────────────────────────────
!pip install Pillow==10.2.0 -q
!pip install timm facenet-pytorch scikit-learn -q

import os
import random
from collections import defaultdict
import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

import torch
import torch.nn as nn
import timm
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from facenet_pytorch import MTCNN
from sklearn.metrics import (
    roc_auc_score, confusion_matrix,
    classification_report, ConfusionMatrixDisplay
)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')

# ──────────────────────────────────────────────────────────
# HÜCRE 3 - Yollar
# 4 senaryo için ayrı klasörler
# ──────────────────────────────────────────────────────────
BASE_PATH   = '/content/drive/MyDrive/deepfake_project/ff_data'
FRAME_BASE  = '/content/drive/MyDrive/deepfake_project/frames_deney10'
MODEL_PATH  = '/content/drive/MyDrive/deepfake_project/models/deney10'
RESULT_PATH = '/content/drive/MyDrive/deepfake_project/results/deney10'

SCENARIOS = ['full', 'crop', 'masked', 'blurred']
SC_LABELS  = {
    'full':    'Full Frame',
    'crop':    'Face Crop',
    'masked':  'Masked',
    'blurred': 'Blurred'
}

for sc in SCENARIOS:
    os.makedirs(os.path.join(FRAME_BASE, sc, 'real'), exist_ok=True)
    os.makedirs(os.path.join(FRAME_BASE, sc, 'fake'), exist_ok=True)
os.makedirs(MODEL_PATH,  exist_ok=True)
os.makedirs(RESULT_PATH, exist_ok=True)

REAL_VIDEO = os.path.join(BASE_PATH,
    'original_sequences', 'youtube', 'c23', 'videos')
FAKE_VIDEO = os.path.join(BASE_PATH,
    'manipulated_sequences', 'Deepfakes', 'c23', 'videos')

# ──────────────────────────────────────────────────────────
# HÜCRE 4 - Video Tabanlı Bölme (SIZINTISIZ)
# ──────────────────────────────────────────────────────────
random.seed(42)

real_videos = sorted(os.listdir(REAL_VIDEO))
fake_videos = sorted(os.listdir(FAKE_VIDEO))

seen_reals = set()
pairs = []
for fv in fake_videos:
    src = fv.split('_')[0] + '.mp4'
    if src in real_videos and src not in seen_reals:
        pairs.append((src, fv))
        seen_reals.add(src)

print(f"Toplam çift: {len(pairs)}")
random.shuffle(pairs)
n       = len(pairs)
n_train = int(n * 0.55)
n_val   = int(n * 0.30)

train_pairs = pairs[:n_train]
val_pairs   = pairs[n_train : n_train + n_val]
test_pairs  = pairs[n_train + n_val:]

tr = set(p[0] for p in train_pairs)
vr = set(p[0] for p in val_pairs)
te = set(p[0] for p in test_pairs)
assert len(tr & vr) == 0, "SIZINTI: train-val!"
assert len(tr & te) == 0, "SIZINTI: train-test!"
assert len(vr & te) == 0, "SIZINTI: val-test!"
print(f"Train: {len(train_pairs)} | Val: {len(val_pairs)} | Test: {len(test_pairs)}")
print("Sızıntı kontrolü geçti! ✅")

# ──────────────────────────────────────────────────────────
# HÜCRE 5 - MTCNN Başlat
# ──────────────────────────────────────────────────────────
mtcnn = MTCNN(image_size=224, margin=20, keep_all=False, device=device)
mtcnn_stats = {'total': 0, 'found': 0, 'missed': 0}
print("MTCNN hazır!")

# ──────────────────────────────────────────────────────────
# HÜCRE 6 - 4 Senaryo Frame Çıkarma
# ──────────────────────────────────────────────────────────
def get_indices(total_frames, n=50):
    """Baştan 25, ortadan 12, sondan 13"""
    if total_frames <= n:
        return np.arange(total_frames)
    n_s = n // 2
    n_m = n // 4
    n_e = n - n_s - n_m
    s = np.linspace(0,             total_frames//3,     n_s, dtype=int)
    m = np.linspace(total_frames//3, 2*total_frames//3, n_m, dtype=int)
    e = np.linspace(2*total_frames//3, total_frames-1,  n_e, dtype=int)
    return np.unique(np.concatenate([s, m, e]))

def save_frame(img_np, path):
    cv2.imwrite(path, cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR))

def process_video(video_path, split_name, video_id, label_dir):
    cap   = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total < 10:
        cap.release()
        return

    indices = get_indices(total)

    for idx in indices:
        mtcnn_stats['total'] += 1
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = cap.read()
        if not ret:
            mtcnn_stats['missed'] += 1
            continue

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        fname     = f"{split_name}_{video_id}__{idx:05d}.jpg"

        # 1. FULL FRAME
        full = cv2.resize(frame_rgb, (224, 224))
        save_frame(full, os.path.join(FRAME_BASE, 'full', label_dir, fname))

        # MTCNN yüz tespiti
        boxes, _ = mtcnn.detect(Image.fromarray(frame_rgb))

        if boxes is not None and len(boxes) > 0:
            mtcnn_stats['found'] += 1
            x1, y1, x2, y2 = [int(v) for v in boxes[0]]
            H, W = frame_rgb.shape[:2]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(W, x2), min(H, y2)

            # 2. FACE CROP
            face = frame_rgb[y1:y2, x1:x2]
            crop = cv2.resize(face, (224, 224)) if face.size > 0 else full
            save_frame(crop, os.path.join(FRAME_BASE, 'crop', label_dir, fname))

            # 3. MASKED (yüz dışı siyah)
            masked = np.zeros_like(frame_rgb)
            masked[y1:y2, x1:x2] = frame_rgb[y1:y2, x1:x2]
            save_frame(cv2.resize(masked, (224, 224)),
                       os.path.join(FRAME_BASE, 'masked', label_dir, fname))

            # 4. BLURRED (yüz dışı bulanık)
            bg      = cv2.GaussianBlur(frame_rgb, (51, 51), 0)
            blurred = bg.copy()
            blurred[y1:y2, x1:x2] = frame_rgb[y1:y2, x1:x2]
            save_frame(cv2.resize(blurred, (224, 224)),
                       os.path.join(FRAME_BASE, 'blurred', label_dir, fname))
        else:
            mtcnn_stats['missed'] += 1
            for sc in ['crop', 'masked', 'blurred']:
                save_frame(full, os.path.join(FRAME_BASE, sc, label_dir, fname))

    cap.release()

def process_split(pair_list, split_name):
    print(f"\n{split_name} ({len(pair_list)} çift) işleniyor...")
    for i, (real_v, fake_v) in enumerate(pair_list):
        if i % 20 == 0:
            print(f"  {i}/{len(pair_list)}...")
        process_video(os.path.join(REAL_VIDEO, real_v),
                      split_name, real_v[:-4], 'real')
        process_video(os.path.join(FAKE_VIDEO, fake_v),
                      split_name, fake_v[:-4], 'fake')
    print(f"{split_name} tamamlandı!")

process_split(train_pairs, 'train')
process_split(val_pairs,   'val')
process_split(test_pairs,  'test')

t = mtcnn_stats['total']
f = mtcnn_stats['found']
m = mtcnn_stats['missed']
print(f"\nMTCNN: Toplam {t} | Bulundu {f} (%{100*f/t:.1f}) | Kaçırıldı {m} (%{100*m/t:.1f})")

# ──────────────────────────────────────────────────────────
# HÜCRE 7 - Dataset ve DataLoader
# ──────────────────────────────────────────────────────────
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

class DeepfakeDataset(Dataset):
    def __init__(self, file_list, transform=None):
        self.file_list = file_list
        self.transform = transform

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        path, label, video_id = self.file_list[idx]
        img = Image.open(path).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, label, video_id

def collate_fn(batch):
    imgs = torch.stack([b[0] for b in batch])
    lbls = torch.tensor([b[1] for b in batch])
    vids = [b[2] for b in batch]
    return imgs, lbls, vids

def get_files(sc, label_dir, label, split):
    folder = os.path.join(FRAME_BASE, sc, label_dir)
    files  = []
    if not os.path.exists(folder):
        return files
    for fname in os.listdir(folder):
        if fname.startswith(split + '_'):
            video_id = fname.split('__')[0]
            files.append((os.path.join(folder, fname), label, video_id))
    return files

def make_loaders(sc):
    tr = (get_files(sc, 'real', 0, 'train') + get_files(sc, 'fake', 1, 'train'))
    va = (get_files(sc, 'real', 0, 'val')   + get_files(sc, 'fake', 1, 'val'))
    te = (get_files(sc, 'real', 0, 'test')  + get_files(sc, 'fake', 1, 'test'))
    print(f"  {SC_LABELS[sc]}: Train {len(tr)} | Val {len(va)} | Test {len(te)}")
    return (
        DataLoader(DeepfakeDataset(tr, transform), batch_size=32,
                   shuffle=True,  num_workers=0, collate_fn=collate_fn),
        DataLoader(DeepfakeDataset(va, transform), batch_size=32,
                   shuffle=False, num_workers=0, collate_fn=collate_fn),
        DataLoader(DeepfakeDataset(te, transform), batch_size=32,
                   shuffle=False, num_workers=0, collate_fn=collate_fn),
    )

# ──────────────────────────────────────────────────────────
# HÜCRE 8 - Model
# pretrained=True + Xavier init + Dropout %40
# ──────────────────────────────────────────────────────────
def make_model():
    model  = timm.create_model('efficientnet_b0', pretrained=True, num_classes=0)
    linear = nn.Linear(1280, 2)
    nn.init.xavier_uniform_(linear.weight)
    nn.init.zeros_(linear.bias)
    model.classifier = nn.Sequential(nn.Dropout(p=0.4), linear)
    return model.to(device)

# ──────────────────────────────────────────────────────────
# HÜCRE 9 - Eğitim Fonksiyonu
# ──────────────────────────────────────────────────────────
def train_model(model, train_loader, val_loader, sc_name):
    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', patience=3, factor=0.5)
    EPOCHS, PATIENCE = 30, 7
    best_loss, wait  = float('inf'), 0
    t_losses, v_losses, t_accs, v_accs = [], [], [], []

    for epoch in range(EPOCHS):
        model.train()
        tl, correct, total = 0, 0, 0
        for imgs, lbls, _ in train_loader:
            imgs, lbls = imgs.to(device), lbls.to(device)
            optimizer.zero_grad()
            out  = model(imgs)
            loss = criterion(out, lbls)
            loss.backward()
            optimizer.step()
            tl += loss.item()
            _, pred = torch.max(out, 1)
            correct += (pred == lbls).sum().item()
            total   += lbls.size(0)
        avg_t = tl / len(train_loader)
        acc_t = 100 * correct / total

        model.eval()
        vl, correct, total = 0, 0, 0
        with torch.no_grad():
            for imgs, lbls, _ in val_loader:
                imgs, lbls = imgs.to(device), lbls.to(device)
                out  = model(imgs)
                loss = criterion(out, lbls)
                vl  += loss.item()
                _, pred = torch.max(out, 1)
                correct += (pred == lbls).sum().item()
                total   += lbls.size(0)
        avg_v = vl / len(val_loader)
        acc_v = 100 * correct / total

        t_losses.append(avg_t); v_losses.append(avg_v)
        t_accs.append(acc_t);   v_accs.append(acc_v)
        scheduler.step(avg_v)
        lr = optimizer.param_groups[0]['lr']

        print(f"  Epoch {epoch+1:02d} | Train {avg_t:.4f}/{acc_t:.1f}% | "
              f"Val {avg_v:.4f}/{acc_v:.1f}% | LR {lr:.6f}")

        if avg_v < best_loss:
            best_loss = avg_v; wait = 0
            torch.save(model.state_dict(),
                       os.path.join(MODEL_PATH, f'best_{sc_name}.pth'))
            print(f"  → Kaydedildi!")
        else:
            wait += 1
            if wait >= PATIENCE:
                print(f"  → Erken durdurma!")
                break

    return t_losses, v_losses, t_accs, v_accs

# ──────────────────────────────────────────────────────────
# HÜCRE 10 - Test Fonksiyonu (Frame + Video Tabanlı)
# NOT: Eğitim çerçeve tabanlı ama test video tabanlı!
# Bu metodolojik tutarsızlık Deneme 8'de giderilmiştir.
# ──────────────────────────────────────────────────────────
def test_model(model, test_loader, sc_name):
    model.load_state_dict(torch.load(
        os.path.join(MODEL_PATH, f'best_{sc_name}.pth')))
    model.eval()

    all_lbl, all_pred, all_prob = [], [], []
    vid_res = defaultdict(lambda: {'votes': [], 'probs': [], 'label': None})

    with torch.no_grad():
        for imgs, lbls, vids in test_loader:
            imgs, lbls = imgs.to(device), lbls.to(device)
            out   = model(imgs)
            probs = torch.softmax(out, dim=1)[:, 1]
            _, pred = torch.max(out, 1)

            all_lbl.extend(lbls.cpu().numpy())
            all_pred.extend(pred.cpu().numpy())
            all_prob.extend(probs.cpu().numpy())

            for vid, p, pb, lb in zip(vids,
                    pred.cpu().numpy(),
                    probs.cpu().numpy(),
                    lbls.cpu().numpy()):
                vid_res[vid]['votes'].append(int(p))
                vid_res[vid]['probs'].append(float(pb))
                vid_res[vid]['label'] = int(lb)

    # Frame tabanlı
    auc_f = roc_auc_score(all_lbl, all_prob)
    acc_f = 100 * sum(p==l for p,l in zip(all_pred,all_lbl)) / len(all_lbl)
    cm_f  = confusion_matrix(all_lbl, all_pred)

    # Video tabanlı (majority voting)
    v_lbl, v_pred, v_prob = [], [], []
    for vid, d in vid_res.items():
        mv = 1 if sum(d['votes']) > len(d['votes'])/2 else 0
        v_lbl.append(d['label'])
        v_pred.append(mv)
        v_prob.append(np.mean(d['probs']))

    auc_v = roc_auc_score(v_lbl, v_prob)
    acc_v = 100 * sum(p==l for p,l in zip(v_pred,v_lbl)) / len(v_lbl)
    cm_v  = confusion_matrix(v_lbl, v_pred)

    print(f"\n  Frame → Acc: %{acc_f:.2f} | AUC: {auc_f:.4f}")
    print(f"  Video → Acc: %{acc_v:.2f} | AUC: {auc_v:.4f}")

    return {
        'frame': {'acc': acc_f, 'auc': auc_f, 'cm': cm_f},
        'video': {'acc': acc_v, 'auc': auc_v, 'cm': cm_v},
    }

# ──────────────────────────────────────────────────────────
# HÜCRE 11 - Ana Döngü: 4 Senaryoyu Eğit ve Test Et
# ──────────────────────────────────────────────────────────
all_results   = {}
all_histories = {}

for sc in SCENARIOS:
    print(f"\n{'='*60}")
    print(f"SENARYO: {SC_LABELS[sc]}")
    print(f"{'='*60}")

    train_loader, val_loader, test_loader = make_loaders(sc)
    model = make_model()
    t_l, v_l, t_a, v_a = train_model(model, train_loader, val_loader, sc)
    results = test_model(model, test_loader, sc)

    all_results[sc]   = results
    all_histories[sc] = {'t_loss': t_l, 'v_loss': v_l,
                         't_acc':  t_a, 'v_acc':  v_a}
    del model
    torch.cuda.empty_cache()

# ──────────────────────────────────────────────────────────
# HÜCRE 12 - Grafik ve Özet
# ──────────────────────────────────────────────────────────
fig = plt.figure(figsize=(24, 20))
fig.suptitle('Deneme 7 - 4 Senaryo Karşılaştırması\n'
             '(Çerçeve Tabanlı Eğitim + Video Tabanlı Test)',
             fontsize=14, fontweight='bold')

for i, sc in enumerate(SCENARIOS):
    res = all_results[sc]
    his = all_histories[sc]

    ax1 = fig.add_subplot(4, 4, i*4 + 1)
    ax1.plot(his['t_loss'], 'b-o', markersize=3, label='Train')
    ax1.plot(his['v_loss'], 'r-o', markersize=3, label='Val')
    ax1.set_title(f'{SC_LABELS[sc]} - Loss')
    ax1.legend(); ax1.grid(True)

    ax2 = fig.add_subplot(4, 4, i*4 + 2)
    ax2.plot(his['t_acc'], 'b-o', markersize=3, label='Train')
    ax2.plot(his['v_acc'], 'r-o', markersize=3, label='Val')
    ax2.set_title(f'{SC_LABELS[sc]} - Accuracy')
    ax2.legend(); ax2.grid(True)

    ax3 = fig.add_subplot(4, 4, i*4 + 3)
    ConfusionMatrixDisplay(
        confusion_matrix=res['frame']['cm'],
        display_labels=['Gerçek', 'Sahte']
    ).plot(ax=ax3, colorbar=False, cmap='Blues')
    ax3.set_title(f'Frame CM\nAcc:%{res["frame"]["acc"]:.1f}')

    ax4 = fig.add_subplot(4, 4, i*4 + 4)
    ConfusionMatrixDisplay(
        confusion_matrix=res['video']['cm'],
        display_labels=['Gerçek', 'Sahte']
    ).plot(ax=ax4, colorbar=False, cmap='Oranges')
    ax4.set_title(f'Video CM\nAcc:%{res["video"]["acc"]:.1f}')

plt.tight_layout()
plt.savefig(os.path.join(RESULT_PATH, 'results_deney10.png'), dpi=120)
plt.show()

# Özet tablo
print(f"\n{'='*65}")
print(f"{'SENARYO':<12} {'FRAME ACC':>10} {'FRAME AUC':>10} "
      f"{'VIDEO ACC':>10} {'VIDEO AUC':>10}")
print(f"{'='*65}")
for sc in SCENARIOS:
    r = all_results[sc]
    print(f"{SC_LABELS[sc]:<12} "
          f"%{r['frame']['acc']:>9.2f} "
          f"{r['frame']['auc']:>10.4f} "
          f"%{r['video']['acc']:>9.2f} "
          f"{r['video']['auc']:>10.4f}")
print(f"{'='*65}")
