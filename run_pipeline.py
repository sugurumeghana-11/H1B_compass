"""
Runs the full H1BCompass pipeline:  clean data -> EDA -> features -> models -> paper numbers -> RAG index.

    python run_pipeline.py            # use the LCA files in data/raw
    python run_pipeline.py --sample   # first create synthetic test data, then run
"""
import argparse

from src import data_prep, eda, features, make_sample_data, models, paper_numbers, rag, assistant

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", action="store_true", help="generate synthetic data first (testing only)")
    args = parser.parse_args()

    if args.sample:
        make_sample_data.main()
    print("\n=== 1. Data cleaning ===");      data_prep.main()
    print("\n=== 2. EDA ===");                eda.main()
    print("\n=== 3. Features ===");           features.main()
    print("\n=== 4. Models ===");             models.main()
    print("\n=== 5. Paper numbers ==="); paper_numbers.main()
    print("\n=== 6. RAG assistant ===");     rag.main()
    print("\n=== 7. Research assistant evaluation ==="); assistant.main()
    print("\nDone. Start the dashboard with:  streamlit run app/app.py")
