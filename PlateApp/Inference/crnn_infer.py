import torch, torchvision.transforms as T
from PIL import Image
from CRNN import CRNN

def load_model(weights_path: str, device: str = "cpu"):
    ckpt = torch.load(weights_path, map_location=device)
    alphabet = ckpt["alphabet"]
    blank_idx = ckpt["blank_idx"]
    img_h, img_w = ckpt["img_h"], ckpt["img_w"]

    model = CRNN(num_classes=len(alphabet)+1)
    model.load_state_dict(ckpt["model"], strict=False)
    model.eval().to(device)

    transform = T.Compose([
        T.Resize((img_h, img_w)),
        T.ToTensor(),
        T.Normalize([0.5,0.5,0.5],[0.5,0.5,0.5])
    ])
    return model, transform, alphabet, blank_idx

def ctc_greedy_decode(logits, alphabet, blank_idx):
    # logits: [T,1,C]
    pred = logits.argmax(2).squeeze(1).tolist()
    res, prev = [], None
    for p in pred:
        if p != blank_idx and p != prev and p < len(alphabet):
            res.append(p)
        prev = p
    return "".join(alphabet[i] for i in res)

def infer_pil(model, transform, alphabet, blank_idx, img_pil, device="cpu"):
    x = transform(img_pil).unsqueeze(0).to(device)  
    with torch.no_grad():
        logits = model(x)                           
    return ctc_greedy_decode(logits, alphabet, blank_idx)