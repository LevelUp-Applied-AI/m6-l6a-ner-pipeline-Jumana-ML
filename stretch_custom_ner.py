"""
Module 6 Week A — Stretch: Custom NER Rules

Extends the base spaCy NER model with a rule-based EntityRuler 
to capture domain-specific climate terminology.
"""

import spacy
import pandas as pd
from spacy.pipeline import EntityRuler
import unicodedata
from ner_pipeline import load_data, evaluate_ner

def setup_entity_ruler(nlp, position="before"):
    """Adds a custom EntityRuler to the spaCy pipeline.
    
    Args:
        nlp: Loaded spaCy Language object.
        position: Where to insert the ruler ('before' or 'after' the 'ner' component).
        
    Returns:
        Updated nlp object.
    """
    # Remove existing ruler if re-running to avoid duplicates
    if "entity_ruler" in nlp.pipe_names:
        nlp.remove_pipe("entity_ruler")

    # Create the ruler
    # 'before="ner"' means rules take priority over the statistical model
    ruler = nlp.add_pipe("entity_ruler", before="ner" if position == "before" else None)

    # Define at least 10 patterns covering at least 3 custom labels and 8 concepts
    patterns = [
        # Concept 1 & 2: International Agreements (AGREEMENT)
        {"label": "CLIMATE_AGREEMENT", "pattern": "Paris Agreement"},
        {"label": "CLIMATE_AGREEMENT", "pattern": "Kyoto Protocol"},
        
        # Concept 3 & 4: Major Events (CLIMATE_EVENT)
        {"label": "CLIMATE_EVENT", "pattern": "COP28"},
        {"label": "CLIMATE_EVENT", "pattern": "COP27"},
        
        # Concept 5 & 6: Technical Reports (REPORT)
        {"label": "CLIMATE_REPORT", "pattern": "IPCC AR6"},
        {"label": "CLIMATE_REPORT", "pattern": "Sixth Assessment Report"},
        
        # Concept 7 & 8: Warming Thresholds (THRESHOLD) - Token patterns
        {"label": "THRESHOLD", "pattern": [{"TEXT": "1.5"}, {"TEXT": {"REGEX": "(°C|degrees|degree)"}}]},
        {"label": "THRESHOLD", "pattern": [{"TEXT": "2"}, {"TEXT": {"REGEX": "(°C|degrees|degree)"}}]},
        
        # Concept 9 & 10: Specific Policies (POLICY)
        {"label": "CLIMATE_POLICY", "pattern": [{"LOWER": "net"}, {"LOWER": "zero"}]},
        {"label": "CLIMATE_POLICY", "pattern": "Nationally Determined Contributions"},
        {"label": "CLIMATE_POLICY", "pattern": "NDC"}
    ]

    ruler.add_patterns(patterns)
    return nlp

def extract_entities_with_ruler(df, nlp):
    """Utility to extract entities using the modified pipeline."""
    en_df = df[df['language'] == 'en']
    entities_data = []
    
    for _, row in en_df.iterrows():
        doc = nlp(row['text'])
        for ent in doc.ents:
            entities_data.append({
                'text_id': row['id'],
                'entity_text': ent.text,
                'entity_label': ent.label_
            })
            
    return pd.DataFrame(entities_data)

if __name__ == "__main__":
    # 1. Load data
    df = load_data()
    gold = pd.read_csv("data/gold_entities.csv")
    
    # Standard labels for evaluation comparison
    standard_labels = ["ORG", "GPE", "DATE", "LAW", "MONEY", "PERSON", "QUANTITY", "LOC", "EVENT", "WORK_OF_ART"]

    # 2. Baseline: Standard spaCy NER
    nlp_base = spacy.load("en_core_web_sm")
    ents_base = extract_entities_with_ruler(df, nlp_base)
    
    # 3. Experiment A: Ruler BEFORE NER (Rules take priority)
    nlp_before = spacy.load("en_core_web_sm")
    nlp_before = setup_entity_ruler(nlp_before, position="before")
    ents_before = extract_entities_with_ruler(df, nlp_before)
    
    # 4. Experiment B: Ruler AFTER NER (Model takes priority)
    nlp_after = spacy.load("en_core_web_sm")
    nlp_after = setup_entity_ruler(nlp_after, position="after")
    ents_after = extract_entities_with_ruler(df, nlp_after)

    # 5. Evaluation (Filtered to Standard Labels)
    def evaluate_filtered(pred_df, gold_df):
        # We only evaluate standard labels because custom labels aren't in gold_entities.csv
        filtered_pred = pred_df[pred_df['entity_label'].isin(standard_labels)]
        return evaluate_ner(filtered_pred, gold_df)

    print("--- Performance Comparison (Standard Labels Only) ---")
    print(f"Base NER:        {evaluate_filtered(ents_base, gold)}")
    print(f"Ruler (Before):  {evaluate_filtered(ents_before, gold)}")
    print(f"Ruler (After):   {evaluate_filtered(ents_after, gold)}")

    # 6. Qualitative Analysis: Custom Labels
    print("\n--- Examples of Custom Entities Found (Ruler Before) ---")
    custom_labels = ["CLIMATE_AGREEMENT", "CLIMATE_EVENT", "CLIMATE_REPORT", "THRESHOLD", "CLIMATE_POLICY"]
    custom_ents = ents_before[ents_before['entity_label'].isin(custom_labels)]
    
    if not custom_ents.empty:
        print(custom_ents.drop_duplicates(subset=['entity_text']).head(10))
    else:
        print("No custom entities found. Check pattern definitions or source text.")

    # Show impact: Did we fix misclassifications?
    print("\n--- Specific Improvement Check ---")
    paris_base = ents_base[ents_base['entity_text'] == "Paris Agreement"]['entity_label'].unique()
    paris_ruler = ents_before[ents_before['entity_text'] == "Paris Agreement"]['entity_label'].unique()
    print(f"Paris Agreement label (Base): {paris_base}")
    print(f"Paris Agreement label (Ruler): {paris_ruler}")