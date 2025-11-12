

<div align="center">
<h1>(IJCNLP-AACL 2025) SurveyGen-I: Consistent Scientific Survey Generation with Evolving Plans and Memory-Guided Writing</h1>

[![arXiv](https://img.shields.io/badge/arXiv-2508.14317-b31b1b.svg)](https://arxiv.org/abs/2508.14317)

<i>
🚀 Tired of fragmented writing and inconsistent citations in AI-generated surveys? <b>SurveyGen-I</b> introduces <b>plan-evolving</b> and <b>memory-guided</b> writing to produce human-level, coherent academic surveys!
</i>
</div>

---

# 🔥 News

* <p style='text-align:justify'><i>2025.10</i>: 🎉 Code and demo papers for <b>SurveyGen-I</b> released on GitHub.</p>  
* <p style='text-align:justify'><i>2025.08</i>: 🎉 Preprint released on <a href="https://arxiv.org/abs/2508.14317">arXiv:2508.14317</a>.</p>  


---

## Introduction


Survey papers are essential to scientific progress but increasingly time-consuming to produce. Existing LLM-based systems often suffer from inconsistent outlines, redundant content, and inaccurate citations.
To address these issues, **SurveyGen-I** introduces a **memory-guided, evolving-plan framework** for writing structured, citation-consistent surveys.

<p align="center">
  <img src="./assets/pipeline.jpg" width="99%">
</p>
<p align="center">
  <img src="./assets/lr.jpg" width="99%">
</p>



---

## ⚙️ How to Use SurveyGen-I



### Step 1 — Create a `config.json`

Create a configuration file `config.json` in the root directory of the project.
This file controls **search**, **writing**, and **export** behavior of SurveyGen-I.

```json
{
  "output_base_dir": "output",

  "paper_search": {
    "database": "semantic scholar",
    "api_key": "not required",
    "start_year": 0,
    "end_year": 2025,
    "paper_limit_per_keyword": 30,
    "expand_top_n_papers": 10,
    "arxiv_only": false
  },

  "llm_service": {
    "endpoint": "https://api.openai.com/v1",
    "api_key": "sk-xxxxxx",
    "model": "gpt-4o-mini-2024-07-18"
  },

  "embedding": {
    "model_name": "BAAI/bge-small-en-v1.5",
    "device": "cuda",
    "normalize_embeddings": true
  },

  "reranker": {
    "model_name": "BAAI/bge-reranker-base"
  },

  "citation_trace": true,
  "enable_outline_update": true,
  "research_topic": "Improving Video Generation with Human Feedback: A Comprehensive Survey",
  "explanation": ""
}
```




#### PDF Download Tips

Change this in your `config.json` under `"paper_search"`:

```json
"arxiv_only": true
```

* `true` → only download PDFs from **arXiv**
* `false` → download from **all sources** 

> ⚠️ **Note:**
> SurveyGen-I downloads research papers **only for local analysis** during the generation process (to extract text for RAG and citation tracing).
> All PDFs remain on your local machine and are **not redistributed or shared** in any form.


#### Performance Tips

> 💡 **Want faster runs?** For quick experiments or debugging, you can disable some advanced features:

```json
"citation_trace": false,
"enable_outline_update": false
```

These will skip citation tracing, and dynamic outline updates —greatly reducing runtime while keeping basic writing functionalities.


#### Hardware Tip

* For **GPU users**, the default `"BAAI/bge-small-en-v1.5"` works efficiently.
* For **CPU only**, change:

  ```json
  "device": "cpu"
  ```
* If you prefer higher embedding quality , you can use `"BAAI/bge-m3"` instead.


### Step 2 — Install dependencies

```bash
pip install -r requirements.txt
```

### Step 3 — Install tectonic (for LaTeX → PDF)

```bash
mkdir -p "$HOME/bin"
cd /tmp
# https://github.com/tectonic-typesetting/tectonic/releases/download/
wget https://github.com/tectonic-typesetting/tectonic/releases/download/tectonic%400.15.0/tectonic-0.15.0-x86_64-unknown-linux-musl.tar.gz

tar -xf tectonic-0.15.0-x86_64-unknown-linux-musl.tar.gz
mv tectonic "$HOME/bin/"
chmod +x "$HOME/bin/tectonic"
export PATH="$HOME/bin:$PATH"
tectonic --version
```

### Step 4 — Run the Pipeline

You can now launch the **SurveyGen-I** pipeline using your `config.json`.

```bash
python run_pipeline.py
```


#### Optional CLI Arguments

You can override settings directly from the command line without editing `config.json`:

| Option                   | Description                                             |
| ------------------------ | ------------------------------------------------------- |
| `--config <path>`        | Path to a custom config file (default: `./config.json`) |
| `--topic "<topic>"`      | Override the research topic                             |
| `--explanation "<text>"` | Override the topic explanation                          |
| `--output <dir>`         | Set a custom output directory                           |
| `--no-trace`             | Disable citation tracing (⚡️ faster run)                |
| `--no-update`            | Disable dynamic outline update (⚡️ faster run)          |

#### Examples

Run the pipeline normally:

```bash
python run_pipeline.py
```

Run with a custom topic and output directory:

```bash
python run_pipeline.py --topic "A Comprehensive Survey on Formal Verification of Neural Networks Methods, Tools, and Future Directions" --output ./outputs/hfvg
```

Disable citation tracing for faster speed:

```bash
python run_pipeline.py --no-trace
```

Disable both tracing and outline update (fastest mode):

```bash
python run_pipeline.py --no-trace --no-update
```


The system will:

1. Parse the research topic and explanation
2. Retrieve and score related literature
3. Generate outline → plan → write subsections
4. Conduct memory-guided outline and writing plan refinement
5. Conduct final survey-level refinement
6. Generate figures
7. Export the final ACM-style survey (Markdown + LaTeX + PDF)

---


## 📝 Demo Papers

| Topic                                                      | Generated Survey                                                                                                                                                                                                                                                            |
|:-----------------------------------------------------------|:----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| **Human Feedback in Video Generation**                     | [Improving Video Generation with Human Feedback — A Comprehensive Survey.pdf](assets/Improving%20Video%20Generation%20with%20Human%20Feedback%20A%20Comprehensive%20Survey.pdf)                                                                                             |
| **Task-Oriented Dialogue Systems**                         | [A Comprehensive Survey on Large Language Models for Task-Oriented Dialogue Systems.pdf](assets/A%20Comprehensive%20Survey%20on%20Large%20Language%20Models%20for%20Task-Oriented%20Dialogue%20Systems.pdf)                                                                 |
| **Vector Databases**                                       | [A Comprehensive Survey of Vector Database Management Systems Foundations, Architectures, and Future Directions.pdf](assets/A%20Comprehensive%20Survey%20of%20Vector%20Database%20Management%20Systems%20Foundations,%20Architectures,%20and%20Future%20Directions.pdf)     |
| **Embodied AI**                                            | [A Comprehensive Survey on Embodied Artificial Intelligence Foundations, Advances, and Future Directions.pdf](assets/A%20Comprehensive%20Survey%20on%20Embodied%20Artificial%20Intelligence%20Foundations,%20Advances,%20and%20Future%20Directions.pdf)                     |
| **Video Generation Efficiency**                            | [A Comprehensive Survey on Efficient Video Generation.pdf](assets/A%20Comprehensive%20Survey%20on%20Efficient%20Video%20Generation.pdf)                                                                                                                                     |
| **Gradient Descent**                                       | [Comprehensive Survey of Gradient Descent and Its Expanding Frontier.pdf](assets/Comprehensive%20Survey%20of%20Gradient%20Descent%20and%20Its%20Expanding%20Frontier.pdf)                                                                                                   |
| **Autonomous Driving (3D Object Detection)**               | [Comprehensive Survey on 3D Object Detection in Autonomous Driving.pdf](assets/Comprehensive%20Survey%20on%203D%20Object%20Detection%20in%20Autonomous%20Driving.pdf)                                                                                                       |
| **Formal Verification of Neural Networks**                 | [Comprehensive Survey on Formal Verification of Neural Networks Foundations, Methods, and Future Directions.pdf](assets/Comprehensive%20Survey%20on%20Formal%20Verification%20of%20Neural%20Networks%20Foundations,%20Methods,%20and%20Future%20Directions.pdf)             |
| **Applications of Large Language Models in Mental Health** | [Applications of Large Language Models in Mental Health Services Capabilities, Challenges, and Future Directions.pdf](assets/Applications%20of%20Large%20Language%20Models%20in%20Mental%20Health%20Services%20Capabilities,%20Challenges,%20and%20Future%20Directions.pdf) |
| **Others** | [...](assets/) |


---


## Citation

If you find this project useful, please cite our paper:

```
@article{chen2025surveygen,
  title={SurveyGen-I: Consistent Scientific Survey Generation with Evolving Plans and Memory-Guided Writing},
  author={Chen, Jing and Yang, Zhiheng and Shen, Yixian and Liu, Jie and Belloum, Adam and Papagainni, Chrysa and Grosso, Paola},
  journal={arXiv preprint arXiv:2508.14317},
  year={2025}
}
```

---

<div align="center">
<i>SurveyGen-I: Turning AI-generated surveys into coherent, citation-grounded scientific literature.</i><br>
⭐ Star this repo if you find it useful! ⭐
</div>

