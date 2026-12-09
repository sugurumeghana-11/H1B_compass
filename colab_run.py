# ===== Run the whole H1BCompass project on the REAL data in Google Colab =====
# 1) Upload h1bcompass.zip to Colab (Files panel), 2) paste this into one cell, 3) run.
import glob, os, shutil, subprocess, sys

if not os.path.exists("/content/h1bcompass"):
    subprocess.check_call(["unzip", "-q", "/content/h1bcompass.zip", "-d", "/content"])
os.chdir("/content/h1bcompass")
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt", "kagglehub"])

# Remove any synthetic sample file so only real data is used
for f in glob.glob("data/raw/SAMPLE_*"):
    os.remove(f)

import kagglehub
src = kagglehub.dataset_download("zongaobian/h1b-lca-disclosure-data-2020-2024")
for f in glob.glob(os.path.join(src, "**", "*"), recursive=True):
    if f.lower().endswith((".csv", ".xlsx")):
        shutil.copy(f, "data/raw/")
print("Raw files:", os.listdir("data/raw"))

subprocess.check_call([sys.executable, "run_pipeline.py"])
print(open("outputs/final_results.md").read())
