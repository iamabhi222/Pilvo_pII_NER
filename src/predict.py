import json
import argparse
import torch
import re
from transformers import AutoTokenizer, AutoModelForTokenClassification
from labels import ID2LABEL, label_is_pii
import os
import torch.nn.functional as F

# --- Validation Helpers ---
def validate_span_text(text, label):
    """Returns False if the text is obviously NOT the label."""
    text = text.lower()
    
    if label == "EMAIL":
        # Must contain 'at' or 'dot' or '@'
        if not any(x in text for x in ["at", "dot", "@"]):
            return False
    
    if label == "PHONE":
        # Must contain digits OR number words
        number_words = {"one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "zero", "oh"}
        has_digit = any(char.isdigit() for char in text)
        has_word = any(w in text.split() for w in number_words)
        if not (has_digit or has_word):
            return False
            
    if label == "CREDIT_CARD":
        # Should be mostly digits or number words, typically long
        if len(text) < 8: 
            return False
            
    return True

def bio_to_spans(text, offsets, preds, probs, threshold=0.80):
    """
    Decodes BIO tags to spans, but ONLY if confidence > threshold.
    """
    spans = []
    current_label = None
    current_start = None
    current_end = None
    current_score = []

    for (start, end), lid, prob in zip(offsets, preds, probs):
        if start == 0 and end == 0: continue # Skip special tokens
        
        label_name = ID2LABEL.get(int(lid), "O")
        
        # Split B-TYPE / I-TYPE
        if label_name == "O":
            if current_label:
                avg_score = sum(current_score) / len(current_score)
                if avg_score >= threshold:
                    spans.append((current_start, current_end, current_label))
                current_label = None
                current_score = []
            continue

        prefix, ent_type = label_name.split("-", 1)

        if prefix == "B":
            if current_label:
                avg_score = sum(current_score) / len(current_score)
                if avg_score >= threshold:
                    spans.append((current_start, current_end, current_label))
            
            current_label = ent_type
            current_start = start
            current_end = end
            current_score = [prob]
            
        elif prefix == "I":
            if current_label == ent_type:
                # Continue
                current_end = end
                current_score.append(prob)
            else:
                # Broken sequence (I- without B-), treat as new B- if high conf, else ignore
                if current_label:
                     avg_score = sum(current_score) / len(current_score)
                     if avg_score >= threshold:
                         spans.append((current_start, current_end, current_label))
                
                current_label = ent_type
                current_start = start
                current_end = end
                current_score = [prob]

    # Flush last
    if current_label:
        avg_score = sum(current_score) / len(current_score)
        if avg_score >= threshold:
            spans.append((current_start, current_end, current_label))

    return spans

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", default="out")
    ap.add_argument("--input", default="data/dev.jsonl")
    ap.add_argument("--output", default="out/dev_pred.json")
    ap.add_argument("--max_length", type=int, default=128) # Matches training
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--threshold", type=float, default=0.40) # Confidence Threshold
    args = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForTokenClassification.from_pretrained(args.model_dir)
    model.to(args.device)
    model.eval()

    results = {}

    with open(args.input, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            text = obj["text"]
            uid = obj["id"]

            enc = tokenizer(
                text,
                return_offsets_mapping=True,
                truncation=True,
                max_length=args.max_length,
                return_tensors="pt",
            )
            offsets = enc["offset_mapping"][0].tolist()
            input_ids = enc["input_ids"].to(args.device)
            attention_mask = enc["attention_mask"].to(args.device)

            with torch.no_grad():
                out = model(input_ids=input_ids, attention_mask=attention_mask)
                logits = out.logits[0]
                
                # Get probabilities and predictions
                probs = F.softmax(logits, dim=-1)
                conf_scores, pred_ids = torch.max(probs, dim=-1)
                
                pred_ids = pred_ids.cpu().tolist()
                conf_scores = conf_scores.cpu().tolist()

            # 1. Decode with Confidence Threshold
            raw_spans = bio_to_spans(text, offsets, pred_ids, conf_scores, threshold=args.threshold)
            
            # 2. Post-processing Validation
            ents = []
            for s, e, lab in raw_spans:
                span_text = text[s:e]
                
                # Filter out garbage
                if validate_span_text(span_text, lab):
                     ents.append({
                        "start": int(s),
                        "end": int(e),
                        "label": lab,
                        "pii": bool(label_is_pii(lab)),
                    })
            
            results[uid] = ents

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"Wrote predictions to {args.output}")

if __name__ == "__main__":
    main()