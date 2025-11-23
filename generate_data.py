import json
import random
from faker import Faker
from tqdm import tqdm

fake = Faker()

# --- 1. Noise Functions ---
def noisy_email(email):
    if random.random() > 0.5:
        return email.replace("@", " at ").replace(".", " dot ").lower()
    return email.lower()

def noisy_phone(phone):
    raw = phone.replace("-", "").replace("(", "").replace(")", "").replace(".", "").replace(" ", "")
    if random.random() > 0.5:
        return " ".join(list(raw)) 
    return raw

def noisy_card(card):
    return card.replace("-", " ")

def noisy_date(date_obj):
    dt = str(date_obj)
    year, month, day = dt.split("-")
    formats = [
        f"{day} {month} {year}", 
        f"{year} {month} {day}", 
        f"{day} of {fake.month_name().lower()} {year}" 
    ]
    return random.choice(formats)

# --- 2. Filler Text & Connectors ---
STT_PREFIXES = ["hello yes", "um hi", "so", "basically", "calling regarding", "my info is", "yes correct", "actually", "uh"]
STT_SUFFIXES = ["please", "thanks", "is that correct", "right", "did you get that", "hello", "over"]
CONNECTORS = [" and ", " also ", " plus ", " and then ", " . ", " , "]

# --- 3. Templates ---
TEMPLATES = [
    ("my email is {entity}", "EMAIL"),
    ("contact me at {entity}", "EMAIL"),
    ("send it to {entity}", "EMAIL"),
    ("my number is {entity}", "PHONE"),
    ("call me on {entity}", "PHONE"),
    ("mobile is {entity}", "PHONE"),
    ("credit card is {entity}", "CREDIT_CARD"),
    ("card number {entity}", "CREDIT_CARD"),
    ("my name is {entity}", "PERSON_NAME"),
    ("i am {entity}", "PERSON_NAME"),
    ("speaking with {entity}", "PERSON_NAME"),
    ("i will travel on {entity}", "DATE"),
    ("date of birth is {entity}", "DATE"),
    ("born on {entity}", "DATE"),
    ("i live in {entity}", "CITY"),
    ("calling from {entity}", "CITY"),
    ("going to {entity}", "LOCATION"),
    ("located in {entity}", "LOCATION"),
]

def generate_single_sample():
    """Generates a text and a list of entities (with offsets relative to this text)"""
    template, label = random.choice(TEMPLATES)
    
    if label == "EMAIL": entity_text = noisy_email(fake.email())
    elif label == "PHONE": entity_text = noisy_phone(fake.phone_number())
    elif label == "CREDIT_CARD": entity_text = noisy_card(fake.credit_card_number())
    elif label == "PERSON_NAME": entity_text = fake.name().lower()
    elif label == "DATE": entity_text = noisy_date(fake.date_object())
    elif label == "CITY": entity_text = fake.city().lower()
    elif label == "LOCATION": entity_text = fake.country().lower()
        
    prefix_text = (random.choice(STT_PREFIXES) + " ") if random.random() > 0.4 else ""
    suffix_text = (" " + random.choice(STT_SUFFIXES)) if random.random() > 0.4 else ""
    
    tpl_prefix = template.split("{entity}")[0]
    tpl_suffix = template.split("{entity}")[1]
    
    full_text = f"{prefix_text}{tpl_prefix}{entity_text}{tpl_suffix}{suffix_text}".strip()
    full_text = " ".join(full_text.split())
    
    try:
        start = full_text.index(entity_text)
        end = start + len(entity_text)
        return full_text, [{"start": start, "end": end, "label": label}]
    except ValueError:
        return None, None

def generate_samples(num_samples, output_file):
    data = []
    
    for _ in tqdm(range(num_samples), desc=f"Generating {output_file}"):
        
        rand = random.random()
        num_parts = 1
        if rand > 0.7: num_parts = 2
        if rand > 0.9: num_parts = 3
        
        combined_text = ""
        combined_entities = []
        
        for i in range(num_parts):
            text, entities = generate_single_sample()
            if not text: continue
            
            if i > 0:
                connector = random.choice(CONNECTORS)
                start_offset = len(combined_text) + len(connector)
                combined_text += connector + text
            else:
                start_offset = 0
                combined_text = text
            
            # Shift entities and add to list
            for ent in entities:
                combined_entities.append({
                    "start": ent["start"] + start_offset,
                    "end": ent["end"] + start_offset,
                    "label": ent["label"]
                })
        
        sample = {
            "id": f"gen_{fake.uuid4()[:8]}",
            "text": combined_text,
            "entities": combined_entities
        }
        data.append(sample)

    with open(output_file, "w", encoding="utf-8") as f:
        for entry in data:
            f.write(json.dumps(entry) + "\n")

if __name__ == "__main__":
    # Generate Train (2500 samples)
    generate_samples(2500, "data/train.jsonl")
    # Generate Dev (400 samples)
    generate_samples(400, "data/dev.jsonl")