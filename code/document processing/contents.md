# Document Processing

- `clean_filings.ipynb` reads `raw_data` and writes cleaned text to `input_data`
- `run_extraction.ipynb` scores the cleaned filings with Llama 3.1 8B
- Logs from the cleaner are in `logs/`
- Model weights are not in the repository; download commands are in `code/scripts/download_models.sh`
