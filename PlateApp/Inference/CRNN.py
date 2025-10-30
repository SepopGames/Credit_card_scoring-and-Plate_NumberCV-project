import torch, torch.nn as nn

class CRNN(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, 3, 1, 1), nn.ReLU(True), nn.MaxPool2d(2,2),      # 48x192 -> 24x96
            nn.Conv2d(64,128,3,1,1), nn.ReLU(True), nn.MaxPool2d(2,2),        # 24x96 -> 12x48
            nn.Conv2d(128,256,3,1,1), nn.ReLU(True),
            nn.Conv2d(256,256,3,1,1), nn.ReLU(True), nn.MaxPool2d((2,2),(2,1), (0,1)),  # 12x48 -> 6x48
            nn.Conv2d(256,512,3,1,1), nn.BatchNorm2d(512), nn.ReLU(True),
            nn.Conv2d(512,512,3,1,1), nn.BatchNorm2d(512), nn.ReLU(True), nn.MaxPool2d((2,2),(2,1),(0,1)),  # 6x48 -> 3x48
            nn.Conv2d(512,512,2,1,0), nn.ReLU(True)  
        )
        self.rnn = nn.LSTM(input_size=512, hidden_size=256, num_layers=2, bidirectional=True, batch_first=False)
        self.classifier = nn.Linear(512, num_classes) 

    def forward(self, x):
        feats = self.features(x)            # [B,512,H',W']
       
        feats = feats.mean(dim=2)           # [B,512,W'] 
        feats = feats.permute(2,0,1)        # [W',B,512]
        seq, _ = self.rnn(feats)            # [W',B,512]
        logits = self.classifier(seq)       # [W',B,C]
        return logits