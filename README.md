# 📉 Customer Churn Predictor + AI Retention Agent

> Predict which customers will leave — then automatically generate personalized retention emails with AI. Plug in your customer data and start saving revenue in minutes.

Built by **Brijesh Dungrani** · AI Engineer & Data Scientist · Dallas, TX

---

## 🚀 What It Does

| Stage | What Happens |
|---|---|
| **Predict** | XGBoost model scores every customer by churn probability |
| **Explain** | SHAP values reveal exactly *why* each customer is at risk |
| **Act** | GPT-4o generates a personalized retention email per customer |
| **Report** | Plotly dashboard shows risk distribution & feature importance |

---

## 🏗️ Architecture

```
customer_data.csv
      │
      ▼
┌────────────────────┐
│  XGBoost Model     │  ← Trained on historical churn patterns
│  churn_model.py    │
└────────┬───────────┘
         │  churn_probability + SHAP factors
         ▼
┌────────────────────┐
│  Retention Agent   │  ← LangChain + GPT-4o
│  retention_agent.py│
└────────┬───────────┘
         │  personalized email
         ▼
     Streamlit UI / Export
```

---

## 📁 Project Structure

```
churn-predictor-ai/
├── app/
│   └── main.py              # Streamlit UI
├── src/
│   ├── churn_model.py       # XGBoost + SHAP training & inference
│   └── retention_agent.py   # LangChain GPT-4o retention email agent
├── data/
│   ├── raw/                 # Your customer CSV goes here
│   ├── processed/           # Cleaned, encoded data
│   └── models/              # Saved model + encoders
├── .env.example
├── requirements.txt
└── README.md
```

---

## ⚡ Quick Start

```bash
git clone https://github.com/brijeshdungrani3317/churn-predictor-ai
cd churn-predictor-ai
pip install -r requirements.txt
cp .env.example .env   # Add your OpenAI key
streamlit run app/main.py
```

---

## 📊 Model Performance (on demo data)

| Metric | Score |
|---|---|
| ROC-AUC | ~0.87 |
| Precision (Churn) | ~0.82 |
| Recall (Churn) | ~0.79 |

---

## 💡 Business Impact

- **5% churn reduction** on a 1,000-customer base = significant MRR saved
- **Fully automated** — no manual outreach needed
- **Explainable AI** — every prediction backed by SHAP reasoning

---

## 🔮 Roadmap

- [ ] HubSpot / Salesforce CRM integration
- [ ] Automated email sending via SendGrid
- [ ] A/B testing for retention message variants
- [ ] Real-time scoring API (FastAPI)

---

*Part of the AI Product Portfolio by Brijesh Dungrani*
