import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification
from predict import bio_to_spans # Import your function
import torch.nn.functional as F

# Load model
model_dir = "out"
tokenizer = AutoTokenizer.from_pretrained(model_dir)
model = AutoModelForTokenClassification.from_pretrained(model_dir)
model.eval()

# A sentence COMPLETELY different from your templates
text = "hey bro can you send the money to jason bourne his email is jason.b@cia.gov and he is in paris now"

inputs = tokenizer(text, return_tensors="pt", return_offsets_mapping=True)
with torch.no_grad():
    logits = model(inputs.input_ids).logits
    probs = F.softmax(logits, dim=-1)
    conf, preds = torch.max(probs, dim=-1)

# Decode
offsets = inputs.offset_mapping[0].tolist()
preds = preds[0].tolist()
conf = conf[0].tolist()

spans = bio_to_spans(text, offsets, preds, conf, threshold=0.4)
print(f"Input: {text}")
print("Detected:", spans)