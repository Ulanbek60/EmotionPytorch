from fastapi import FastAPI, HTTPException, UploadFile, File
import torch
import torchaudio
import  uvicorn
from torchaudio import transforms
import torch.nn as nn
import torch.nn.functional as F
import io
import soundfile as sf


class Emotional(nn.Module):
  def __init__(self):
    super().__init__()
    self.first = nn.Sequential(
        nn.Conv2d(1, 32, kernel_size=3, padding=1), nn.ReLU(),
        nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(),
        nn.MaxPool2d(2),
        nn.AdaptiveAvgPool2d((64, 64)),

        nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.ReLU(),
        nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.ReLU(),
        nn.MaxPool2d(2),
        nn.AdaptiveAvgPool2d((32, 32)),

        nn.Conv2d(128, 128, kernel_size=3, padding=1), nn.ReLU(),
        nn.Conv2d(128, 256, kernel_size=3, padding=1), nn.ReLU(),
        nn.MaxPool2d(2),
        nn.AdaptiveAvgPool2d((16, 16)),

        nn.Conv2d(256, 256, kernel_size=3, padding=1), nn.ReLU(),
        nn.Conv2d(256, 512, kernel_size=3, padding=1), nn.ReLU(),
        nn.MaxPool2d(2),
        nn.AdaptiveAvgPool2d((8, 8)),
    )

    self.second = nn.Sequential(
        nn.Flatten(),
        nn.Linear(512 * 8 * 8, 1024),
        nn.ReLU(),
        nn.Dropout(0.5),
        nn.Linear(1024, len(emotion))
    )

  def forward(self, x):
    #  x = x.unsqueeze(1)
     x = self.first(x)
     x = self.second(x)
     return x

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

transform = transforms.MelSpectrogram(
    sample_rate=48000,
    n_mels=64
)

max_len = 500

emotion = torch.load('labels.pth')
index_to_label = {ind : lab for ind, lab in enumerate(emotion)}
model = Emotional()
model.load_state_dict(torch.load('model_emotion.pth', map_location=device))
model.to(device)
model.eval()


def change_audio(waveform, sr):
    if sr != 48000:
        waveform = torchaudio.transforms.Resample(sr, 48000)(waveform)

    if transform:
        spec = transform(waveform)
    else:
        spec = waveform

    if spec.shape[-1] > max_len:
        spec = spec[:, :, :max_len]
    elif spec.shape[-1] < max_len:
        spec = F.pad(spec, (0, max_len - spec.shape[-1]))

    return spec

audio_app = FastAPI()

@audio_app.post('/predict/')
async def predict_audio(file: UploadFile = File(...)):
    try:
        data = await file.read()
        if not data:
            raise HTTPException(status_code=400, detail='Пустой файл')

        wf, sr = sf.read(io.BytesIO(data), dtype='float32')
        wf = torch.tensor(wf, dtype=torch.float32)

        if wf.ndim == 1:
            wf = wf.unsqueeze(0)
        elif wf.ndim == 2:
            wf = wf.mean(dim=1).unsqueeze(0)

        spec = change_audio(wf, sr)
        spec = spec.unsqueeze(0).to(device)

        with torch.no_grad():
            y_pred = model(spec)
            pred_ind = torch.argmax(y_pred, dim=1).item()
            pred_class = index_to_label[pred_ind]

        return {"Index": pred_ind, "Emotion": pred_class}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == '__main__':
    uvicorn.run(audio_app, host='127.0.0.1', port=8000 )