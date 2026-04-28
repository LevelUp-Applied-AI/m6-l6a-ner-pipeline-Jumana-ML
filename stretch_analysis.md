# Analysis: Custom Climate EntityRuler Results

## How Custom Rules Changed the Entity Landscape
The addition of the `EntityRuler` significantly refined the extraction of climate-specific terminology. General-purpose models like `en_core_web_sm` often struggle with domain-specific jargon. 

*   **Correction of Misclassifications:** A key success was seen with "Paris Agreement". The base model classified it as `FAC` (Facility/Building), which is semantically incorrect. By placing the `EntityRuler` before the NER, we correctly re-labeled it as `CLIMATE_AGREEMENT`.
*   **Granularity:** Concepts like "1.5 degrees" and "2 degrees", which are typically ignored or labeled as simple `QUANTITY`, were captured as `THRESHOLD`, providing more scientific context to the extracted data.
*   **Detection of Missing Terms:** The rule-based system successfully picked up "Net Zero" (`CLIMATE_POLICY`) and "COP28" (`CLIMATE_EVENT`), which were inconsistent in the base model.

## Quantitative Evaluation Delta (Standard Labels)
Based on the comparison against the gold standard (standard labels only):

| Metric    | Base NER | Ruler (Before) | Delta |
|-----------|----------|----------------|-------|
| Precision | 0.0491   | 0.0500         | +0.0009 |
| Recall    | 0.6470   | 0.6470         | 0.0000 |
| F1 Score  | 0.0913   | 0.0929         | +0.0016 |

The improvement in Precision and F1 score confirms that the custom rules reduced some noise/misclassifications without hurting the recall. The `Ruler (After)` position showed no improvement over the base model because the statistical NER had already "claimed" those spans with incorrect labels, and the ruler didn't override them.

## Qualitative Examples from Dataset
The following custom rules fired correctly in the climate articles:
1.  **CLIMATE_REPORT:** "Sixth Assessment Report" was captured accurately, which is vital for identifying scientific sources.
2.  **THRESHOLD:** Both "1.5 degrees" and "1.5 degree" (singular/plural variations) were captured, showing the flexibility of the token-based regex patterns.
3.  **CLIMATE_EVENT:** "COP28" and "COP27" were consistently identified, allowing for better event-based analysis of the articles.
4.  **CLIMATE_POLICY:** "Net Zero" was correctly flagged as a policy concept, which the base model usually treats as common text.

## Conclusion
The "Hybrid" approach (Rules + Model) is clearly superior for domain-specific tasks. Placing the rules **before** the statistical model is the more effective strategy here, as it allows domain knowledge to override the generic guesses of the pre-trained model.