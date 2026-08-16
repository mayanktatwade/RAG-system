"""
Export Benchmark Results to CSV for Manual LLM Judging
=======================================================
Reads raw_outputs JSON and exports to CSV format for uploading to Claude/ChatGPT
for manual scoring.
"""

import json
import csv
from pathlib import Path

# Paths
RESULTS_DIR = Path(__file__).parent / "results"
RAW_OUTPUTS_DIR = RESULTS_DIR / "raw_outputs"
OUTPUT_CSV = RESULTS_DIR / "manual_judging_input.csv"

def export_to_csv():
    """Export all results to CSV for manual judging."""
    
    # Find all result files
    result_files = list(RAW_OUTPUTS_DIR.glob("*_results.json"))
    
    if not result_files:
        print("No result files found!")
        return
    
    all_rows = []
    
    for result_file in result_files:
        print(f"Processing {result_file.name}...")
        
        with open(result_file, encoding="utf-8") as f:
            results = json.load(f)
        
        for r in results:
            # Extract chunk texts
            chunk_texts = "\n\n---CHUNK---\n\n".join([
                chunk['text'] for chunk in r.get('chunks', [])
            ])
            
            row = {
                'system': r.get('system', ''),
                'question_id': r.get('id', ''),
                'question': r.get('question', ''),
                'answer': r.get('answer', ''),
                'retrieved_chunks': chunk_texts,
                'sources': '; '.join(r.get('sources', [])),
                'latency_s': r.get('latency_s', 0),
                'refused': r.get('refused', False),
                # Empty columns for manual scoring
                'faithfulness_score': '',
                'answer_relevancy_score': '',
                'context_precision_score': '',
                'judge_notes': ''
            }
            all_rows.append(row)
    
    # Write to CSV
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    
    fieldnames = [
        'system', 'question_id', 'question', 'answer', 
        'retrieved_chunks', 'sources', 'latency_s', 'refused',
        'faithfulness_score', 'answer_relevancy_score', 
        'context_precision_score', 'judge_notes'
    ]
    
    with open(OUTPUT_CSV, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)
    
    print(f"\n✓ Exported {len(all_rows)} results to {OUTPUT_CSV}")
    print(f"\nUpload this CSV to Claude/ChatGPT with the following prompt:")
    print("-" * 80)
    print(JUDGING_PROMPT)
    print("-" * 80)

JUDGING_PROMPT = """
Please score each row in this CSV based on the following RAGAS metrics:

1. **Faithfulness** (0.0-1.0): Are all claims in the answer supported by the retrieved chunks?
   - 1.0 = Every claim has evidence in chunks
   - 0.5 = Some claims unsupported
   - 0.0 = Most claims unsupported or hallucinated

2. **Answer Relevancy** (0.0-1.0): Does the answer directly address the question?
   - 1.0 = Directly answers the question
   - 0.5 = Partially relevant
   - 0.0 = Completely off-topic or refuses when it shouldn't

3. **Context Precision** (0.0-1.0): What fraction of retrieved chunks are actually relevant to the question?
   - Count relevant chunks / total chunks (5)
   - Example: 3 relevant out of 5 = 0.6

Fill in the 'faithfulness_score', 'answer_relevancy_score', and 'context_precision_score' columns.
Add any notes to 'judge_notes' column.

Return the completed CSV.
"""

if __name__ == "__main__":
    export_to_csv()
