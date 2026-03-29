"""
retention_agent.py
------------------
AI agent that generates hyper-personalized retention offers
for at-risk customers using LangChain + GPT-4o.
"""

import os
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from dotenv import load_dotenv

load_dotenv()

RETENTION_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a world-class customer success manager.
Your job is to write a short, warm, personalized retention email for an at-risk customer.

Rules:
- Keep it under 120 words
- Sound human, not corporate
- Address their specific risk factors
- Offer something concrete (discount, upgrade, free support call)
- End with a single clear CTA
- Do NOT mention "churn" or "risk" — keep it positive
"""),
    ("human", """Customer Profile:
- Tenure: {tenure_months} months
- Monthly Plan: ${monthly_charges}/mo
- Risk Tier: {risk_tier}
- Top Risk Factors: {risk_factors}
- Products Used: {num_products}
- Days Since Last Login: {last_login_days_ago}

Write a personalized retention email for this customer."""),
])


def generate_retention_message(customer: dict, prediction: dict) -> str:
    """
    Generate a personalized retention email for a customer.

    Args:
        customer: raw customer feature dict
        prediction: output from churn_model.predict_churn()

    Returns:
        Personalized retention email string
    """
    llm = ChatOpenAI(model="gpt-4o", temperature=0.7,
                     api_key=os.getenv("OPENAI_API_KEY"))
    chain = RETENTION_PROMPT | llm

    factors_text = ", ".join(
        f["feature"].replace("_", " ") for f in prediction["top_risk_factors"]
    )

    response = chain.invoke({
        "tenure_months":      customer.get("tenure_months", "N/A"),
        "monthly_charges":    customer.get("monthly_charges", "N/A"),
        "risk_tier":          prediction["risk_tier"],
        "risk_factors":       factors_text,
        "num_products":       customer.get("num_products", "N/A"),
        "last_login_days_ago": customer.get("last_login_days_ago", "N/A"),
    })
    return response.content
