"""
SalesGenieAI - FastAPI Application Entry Point
All API routes, startup/shutdown lifecycle, and middleware.
Run: uvicorn backend.main:app --reload --port 8000
"""

import logging
import os
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, Depends, HTTPException, UploadFile, File, Query, Body
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, EmailStr

from backend.config import settings
from backend.firebase_config import initialize_firebase
from backend.auth import (
    UserCreate, UserLogin, Token,
    register_user, login_user, get_current_user, require_role
)
from backend.crm.customer_management import (
    create_customer, get_customer, update_customer, delete_customer,
    list_customers, get_customer_360, get_customer_stats, bulk_update_segments,
)
from backend.crm.lead_management import (
    create_lead, get_lead, update_lead, delete_lead, list_leads,
    advance_stage, log_activity, get_pipeline_kanban, get_lead_stats, bulk_score_leads,
)
from backend.crm.opportunity_management import (
    create_opportunity, get_opportunity, update_opportunity, delete_opportunity,
    list_opportunities, advance_stage as advance_opp_stage,
    get_pipeline_summary, get_ai_opportunity_insights, get_forecast_by_close_date,
)
from backend.analytics.sales_analysis import (
    get_revenue_overview, get_product_performance, get_conversion_metrics,
    get_sales_by_period, get_target_achievement, get_ai_sales_report,
)
from backend.analytics.customer_analysis import (
    get_customer_overview, get_customer_growth_trend, get_retention_analysis,
    get_top_customers, get_churn_risk_report, get_clv_analysis, get_cohort_analysis,
)
from backend.analytics.reports import (
    generate_pdf_report, generate_excel_report, generate_csv_report, get_report_history,
)
from backend.ai.sales_agent import sales_agent
from backend.ai.email_agent import email_agent, EMAIL_TYPES
from backend.ai.whatsapp_agent import whatsapp_agent, WHATSAPP_MESSAGE_TYPES
from backend.ai.gemini_service import generate_response
from backend.ml.sales_forecasting import generate_full_forecast
from backend.ml.customer_segmentation import get_segment_summary
from backend.ml.lead_scoring import train as train_lead_scoring, get_feature_importance
from backend.ml.churn_prediction import train as train_churn, get_at_risk_customers
from backend.services.notification_service import (
    start_scheduler, stop_scheduler, get_scheduler_status, trigger_automation_manually
)
from backend.database import customers_db, sales_db, leads_db, products_db, batch_create

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


# ── Lifespan ──────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown event handlers."""
    logger.info("SalesGenieAI starting up...")
    initialize_firebase()
    start_scheduler()
    logger.info("SalesGenieAI ready on http://%s:%s", settings.app_host, settings.app_port)
    yield
    logger.info("SalesGenieAI shutting down...")
    stop_scheduler()


# ── App Init ──────────────────────────────────────────────────────────────────

app = FastAPI(
    title="SalesGenieAI API",
    description="AI-Powered Sales Intelligence & CRM Platform",
    version="1.0.0",
    docs_url="/api/docs",
    redoc_url="/api/redoc",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins_list + ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve frontend static files
frontend_path = os.path.join(os.path.dirname(__file__), "..", "frontend")
if os.path.exists(frontend_path):
    app.mount("/app", StaticFiles(directory=frontend_path, html=True), name="frontend")


# ── Pydantic Request Models ───────────────────────────────────────────────────

class ChatRequest(BaseModel):
    message: str
    context: Optional[str] = None

class EmailRequest(BaseModel):
    email_type: str
    customer_id: str
    extra_context: Optional[str] = None
    send: bool = True

class WhatsAppRequest(BaseModel):
    message_type: str
    customer_id: str
    extra_context: Optional[str] = None

class BulkEmailRequest(BaseModel):
    email_type: str
    segment: Optional[str] = None
    customer_ids: Optional[List[str]] = None
    extra_context: Optional[str] = None
    dry_run: bool = False

class AutomationRequest(BaseModel):
    automation_type: str

class StageAdvanceRequest(BaseModel):
    stage: str
    notes: str = ""

class ActivityLogRequest(BaseModel):
    activity_type: str
    notes: str = ""


# ── Health Check ──────────────────────────────────────────────────────────────

@app.get("/", tags=["Health"])
async def root():
    return {"message": "SalesGenieAI API is running", "version": "1.0.0", "docs": "/api/docs"}

@app.get("/api/health", tags=["Health"])
async def health_check():
    return {
        "status": "healthy",
        "app": settings.app_name,
        "environment": settings.app_env,
        "scheduler": get_scheduler_status(),
    }


# ── Authentication ─────────────────────────────────────────────────────────────

@app.post("/api/auth/register", tags=["Auth"])
async def register(user: UserCreate):
    return await register_user(user)

@app.post("/api/auth/login", response_model=Token, tags=["Auth"])
async def login(user: UserLogin):
    return await login_user(user)

@app.get("/api/auth/me", tags=["Auth"])
async def me(current_user=Depends(get_current_user)):
    return current_user


# ── Dashboard ──────────────────────────────────────────────────────────────────

@app.get("/api/dashboard", tags=["Dashboard"])
async def dashboard(current_user=Depends(get_current_user)):
    """Unified dashboard data: KPIs, revenue, customers, leads, pipeline."""
    return {
        "revenue": get_revenue_overview(),
        "customers": get_customer_stats(),
        "leads": get_lead_stats(),
        "pipeline": get_pipeline_summary(),
        "conversion": get_conversion_metrics(),
    }


# ── Customers ─────────────────────────────────────────────────────────────────

@app.get("/api/customers", tags=["Customers"])
async def list_customers_endpoint(
    limit: int = Query(100, le=500),
    segment: Optional[str] = Query(None),
    search: Optional[str] = Query(None),
    current_user=Depends(get_current_user),
):
    return list_customers(limit=limit, segment=segment, search=search)

@app.post("/api/customers", tags=["Customers"])
async def create_customer_endpoint(data: Dict[str, Any] = Body(...), current_user=Depends(get_current_user)):
    return create_customer(data)

@app.get("/api/customers/stats", tags=["Customers"])
async def customer_stats(current_user=Depends(get_current_user)):
    return get_customer_stats()

@app.get("/api/customers/{customer_id}", tags=["Customers"])
async def get_customer_endpoint(customer_id: str, full: bool = False, current_user=Depends(get_current_user)):
    result = get_customer(customer_id, full_profile=full)
    if not result:
        raise HTTPException(404, "Customer not found")
    return result

@app.get("/api/customers/{customer_id}/360", tags=["Customers"])
async def customer_360(customer_id: str, current_user=Depends(get_current_user)):
    return get_customer_360(customer_id)

@app.put("/api/customers/{customer_id}", tags=["Customers"])
async def update_customer_endpoint(customer_id: str, data: Dict[str, Any] = Body(...), current_user=Depends(get_current_user)):
    return update_customer(customer_id, data)

@app.delete("/api/customers/{customer_id}", tags=["Customers"])
async def delete_customer_endpoint(customer_id: str, current_user=Depends(require_role("admin", "sales_manager"))):
    return {"deleted": delete_customer(customer_id)}

@app.post("/api/customers/bulk-segment", tags=["Customers"])
async def update_segments(current_user=Depends(require_role("admin", "sales_manager"))):
    return bulk_update_segments()


# ── Leads ─────────────────────────────────────────────────────────────────────

@app.get("/api/leads", tags=["Leads"])
async def list_leads_endpoint(
    limit: int = Query(100, le=500),
    stage: Optional[str] = None,
    category: Optional[str] = None,
    current_user=Depends(get_current_user),
):
    return list_leads(limit=limit, stage=stage, category=category)

@app.post("/api/leads", tags=["Leads"])
async def create_lead_endpoint(data: Dict[str, Any] = Body(...), current_user=Depends(get_current_user)):
    return create_lead(data)

@app.get("/api/leads/stats", tags=["Leads"])
async def lead_stats(current_user=Depends(get_current_user)):
    return get_lead_stats()

@app.get("/api/leads/kanban", tags=["Leads"])
async def lead_kanban(current_user=Depends(get_current_user)):
    return get_pipeline_kanban()

@app.get("/api/leads/{lead_id}", tags=["Leads"])
async def get_lead_endpoint(lead_id: str, current_user=Depends(get_current_user)):
    result = get_lead(lead_id)
    if not result:
        raise HTTPException(404, "Lead not found")
    return result

@app.put("/api/leads/{lead_id}", tags=["Leads"])
async def update_lead_endpoint(lead_id: str, data: Dict[str, Any] = Body(...), current_user=Depends(get_current_user)):
    return update_lead(lead_id, data)

@app.post("/api/leads/{lead_id}/stage", tags=["Leads"])
async def advance_lead_stage(lead_id: str, body: StageAdvanceRequest, current_user=Depends(get_current_user)):
    return advance_stage(lead_id, body.stage, body.notes)

@app.post("/api/leads/{lead_id}/activity", tags=["Leads"])
async def log_lead_activity(lead_id: str, body: ActivityLogRequest, current_user=Depends(get_current_user)):
    return log_activity(lead_id, body.activity_type, body.notes)

@app.post("/api/leads/bulk-score", tags=["Leads"])
async def bulk_score(current_user=Depends(require_role("admin", "sales_manager"))):
    return bulk_score_leads()


# ── Opportunities ─────────────────────────────────────────────────────────────

@app.get("/api/opportunities", tags=["Opportunities"])
async def list_opps(limit: int = 100, stage: Optional[str] = None, current_user=Depends(get_current_user)):
    return list_opportunities(limit=limit, stage=stage)

@app.post("/api/opportunities", tags=["Opportunities"])
async def create_opp(data: Dict[str, Any] = Body(...), current_user=Depends(get_current_user)):
    return create_opportunity(data)

@app.get("/api/opportunities/pipeline", tags=["Opportunities"])
async def opp_pipeline(current_user=Depends(get_current_user)):
    return get_pipeline_summary()

@app.get("/api/opportunities/{opp_id}", tags=["Opportunities"])
async def get_opp(opp_id: str, current_user=Depends(get_current_user)):
    result = get_opportunity(opp_id)
    if not result:
        raise HTTPException(404, "Opportunity not found")
    return result

@app.put("/api/opportunities/{opp_id}", tags=["Opportunities"])
async def update_opp(opp_id: str, data: Dict[str, Any] = Body(...), current_user=Depends(get_current_user)):
    return update_opportunity(opp_id, data)

@app.post("/api/opportunities/{opp_id}/stage", tags=["Opportunities"])
async def advance_opp(opp_id: str, body: StageAdvanceRequest, current_user=Depends(get_current_user)):
    return advance_opp_stage(opp_id, body.stage, body.notes)


# ── Analytics ─────────────────────────────────────────────────────────────────

@app.get("/api/analytics/revenue", tags=["Analytics"])
async def revenue_overview(current_user=Depends(get_current_user)):
    return get_revenue_overview()

@app.get("/api/analytics/revenue/period", tags=["Analytics"])
async def revenue_by_period(period: str = "monthly", current_user=Depends(get_current_user)):
    return get_sales_by_period(period)

@app.get("/api/analytics/products", tags=["Analytics"])
async def product_performance(current_user=Depends(get_current_user)):
    return get_product_performance()

@app.get("/api/analytics/conversion", tags=["Analytics"])
async def conversion_metrics(current_user=Depends(get_current_user)):
    return get_conversion_metrics()

@app.get("/api/analytics/targets", tags=["Analytics"])
async def target_achievement(current_user=Depends(get_current_user)):
    return get_target_achievement()

@app.get("/api/analytics/customers/overview", tags=["Analytics"])
async def customer_analytics(current_user=Depends(get_current_user)):
    return get_customer_overview()

@app.get("/api/analytics/customers/growth", tags=["Analytics"])
async def customer_growth(months: int = 12, current_user=Depends(get_current_user)):
    return get_customer_growth_trend(months)

@app.get("/api/analytics/customers/retention", tags=["Analytics"])
async def retention_analysis(current_user=Depends(get_current_user)):
    return get_retention_analysis()

@app.get("/api/analytics/customers/churn", tags=["Analytics"])
async def churn_report(limit: int = 50, current_user=Depends(get_current_user)):
    return get_churn_risk_report(limit)

@app.get("/api/analytics/customers/clv", tags=["Analytics"])
async def clv_analysis(current_user=Depends(get_current_user)):
    return get_clv_analysis()

@app.get("/api/analytics/customers/cohort", tags=["Analytics"])
async def cohort_analysis(current_user=Depends(get_current_user)):
    return get_cohort_analysis()

@app.get("/api/analytics/ai-report", tags=["Analytics"])
async def ai_sales_report(period: str = "monthly", current_user=Depends(get_current_user)):
    return get_ai_sales_report(period)


# ── AI Chat ───────────────────────────────────────────────────────────────────

@app.post("/api/chat", tags=["AI Chat"])
async def chat(body: ChatRequest, current_user=Depends(get_current_user)):
    response = sales_agent.chat(body.message, body.context)
    return {"response": response, "query": body.message}

@app.get("/api/chat/insights", tags=["AI Chat"])
async def business_insights(current_user=Depends(get_current_user)):
    return sales_agent.get_business_insights()

@app.get("/api/chat/performance", tags=["AI Chat"])
async def performance_analysis(period: str = "monthly", current_user=Depends(get_current_user)):
    return sales_agent.analyze_performance(period)


# ── Email AI ──────────────────────────────────────────────────────────────────

@app.post("/api/email/generate", tags=["Email"])
async def generate_email_endpoint(body: EmailRequest, current_user=Depends(get_current_user)):
    return email_agent.generate_and_send(
        body.email_type, body.customer_id, body.extra_context, body.send
    )

@app.post("/api/email/bulk", tags=["Email"])
async def bulk_email(body: BulkEmailRequest, current_user=Depends(require_role("admin", "sales_manager", "marketing_team"))):
    return email_agent.bulk_campaign(
        body.email_type, body.segment, body.customer_ids, body.extra_context, body.dry_run
    )

@app.post("/api/email/preview", tags=["Email"])
async def preview_email(body: EmailRequest, current_user=Depends(get_current_user)):
    return email_agent.preview_email(body.email_type, body.customer_id)

@app.get("/api/email/types", tags=["Email"])
async def email_types():
    return {"types": EMAIL_TYPES}


# ── WhatsApp AI ───────────────────────────────────────────────────────────────

@app.post("/api/whatsapp/send", tags=["WhatsApp"])
async def send_whatsapp(body: WhatsAppRequest, current_user=Depends(get_current_user)):
    return whatsapp_agent.send_personalized_message(body.message_type, body.customer_id, body.extra_context)

@app.get("/api/whatsapp/webhook", tags=["WhatsApp"])
async def verify_whatsapp_webhook(
    hub_mode: str = Query(alias="hub.mode", default=""),
    hub_token: str = Query(alias="hub.verify_token", default=""),
    hub_challenge: str = Query(alias="hub.challenge", default=""),
):
    from backend.services.whatsapp_service import verify_webhook
    challenge = verify_webhook(hub_mode, hub_token, hub_challenge)
    if challenge:
        return int(challenge)
    raise HTTPException(403, "Webhook verification failed")

@app.post("/api/whatsapp/webhook", tags=["WhatsApp"])
async def whatsapp_webhook(payload: Dict[str, Any] = Body(...)):
    return whatsapp_agent.handle_incoming_message(payload)

@app.get("/api/whatsapp/message-types", tags=["WhatsApp"])
async def whatsapp_message_types():
    return {"types": WHATSAPP_MESSAGE_TYPES}


# ── ML Training & Predictions ─────────────────────────────────────────────────

@app.post("/api/ml/train/lead-scoring", tags=["ML"])
async def train_lead_model(current_user=Depends(require_role("admin", "sales_manager"))):
    leads = leads_db.list_all(limit=5000)
    return train_lead_scoring(leads)

@app.post("/api/ml/train/churn", tags=["ML"])
async def train_churn_model(current_user=Depends(require_role("admin", "sales_manager"))):
    customers = customers_db.list_all(limit=5000)
    return train_churn(customers)

@app.post("/api/ml/train/recommendations", tags=["ML"])
async def train_recommendations(current_user=Depends(require_role("admin", "sales_manager"))):
    from backend.ml.recommendation import recommendation_engine
    return recommendation_engine.train()

@app.post("/api/ml/forecast", tags=["ML"])
async def forecast(current_user=Depends(get_current_user)):
    sales = sales_db.list_all(limit=10000)
    return generate_full_forecast(sales)

@app.get("/api/ml/segments", tags=["ML"])
async def segmentation(current_user=Depends(get_current_user)):
    customers = customers_db.list_all(limit=5000)
    return get_segment_summary(customers)

@app.get("/api/ml/lead-scoring/feature-importance", tags=["ML"])
async def lead_feature_importance(current_user=Depends(get_current_user)):
    return get_feature_importance()

@app.get("/api/ml/churn/at-risk", tags=["ML"])
async def at_risk_customers(threshold: float = 60.0, current_user=Depends(get_current_user)):
    customers = customers_db.list_all(limit=500)
    return get_at_risk_customers(customers, threshold)

@app.post("/api/ml/predict/lead", tags=["ML"])
async def predict_lead(data: Dict[str, Any] = Body(...), current_user=Depends(get_current_user)):
    from backend.ml.lead_scoring import predict
    return predict(data)

@app.post("/api/ml/predict/churn", tags=["ML"])
async def predict_churn_endpoint(data: Dict[str, Any] = Body(...), current_user=Depends(get_current_user)):
    from backend.ml.churn_prediction import predict
    return predict(data)

@app.post("/api/ml/recommend/{customer_id}", tags=["ML"])
async def recommend(customer_id: str, current_user=Depends(get_current_user)):
    from backend.ml.recommendation import recommendation_engine
    recommendation_engine.load()
    return recommendation_engine.get_recommendations(customer_id)


# ── Reports ───────────────────────────────────────────────────────────────────

@app.get("/api/reports/pdf", tags=["Reports"])
async def download_pdf(report_type: str = "full", current_user=Depends(get_current_user)):
    pdf_bytes = generate_pdf_report(report_type)
    filename = f"salesgenieai_report_{report_type}_{datetime.now().strftime('%Y%m%d')}.pdf"
    return StreamingResponse(
        iter([pdf_bytes]),
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )

@app.get("/api/reports/excel", tags=["Reports"])
async def download_excel(current_user=Depends(get_current_user)):
    excel_bytes = generate_excel_report()
    filename = f"salesgenieai_report_{datetime.now().strftime('%Y%m%d')}.xlsx"
    return StreamingResponse(
        iter([excel_bytes]),
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )

@app.get("/api/reports/csv", tags=["Reports"])
async def download_csv(dataset: str = "revenue", current_user=Depends(get_current_user)):
    csv_bytes = generate_csv_report(dataset)
    filename = f"salesgenieai_{dataset}_{datetime.now().strftime('%Y%m%d')}.csv"
    return StreamingResponse(
        iter([csv_bytes]),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )

@app.get("/api/reports/history", tags=["Reports"])
async def report_history(current_user=Depends(get_current_user)):
    return get_report_history()


# ── Data Upload ───────────────────────────────────────────────────────────────

@app.post("/api/upload/sales", tags=["Data"])
async def upload_sales_csv(
    file: UploadFile = File(...),
    current_user=Depends(require_role("admin", "sales_manager")),
):
    """Upload a CSV file with sales data. Auto-processes and stores in Firestore."""
    import io
    import pandas as pd
    from backend.ml.preprocessing import clean_dataframe, handle_missing_values

    content = await file.read()
    df = pd.read_csv(io.BytesIO(content))
    df = clean_dataframe(df)
    df = handle_missing_values(df)
    records = df.to_dict(orient="records")
    created = batch_create("sales", records)
    return {"uploaded": len(created), "filename": file.filename}

@app.post("/api/upload/customers", tags=["Data"])
async def upload_customers_csv(
    file: UploadFile = File(...),
    current_user=Depends(require_role("admin", "sales_manager")),
):
    import io
    import pandas as pd
    from backend.ml.preprocessing import clean_dataframe, handle_missing_values

    content = await file.read()
    df = pd.read_csv(io.BytesIO(content))
    df = clean_dataframe(df)
    df = handle_missing_values(df)
    records = df.to_dict(orient="records")
    created = batch_create("customers", records)
    return {"uploaded": len(created), "filename": file.filename}


# ── Automation ─────────────────────────────────────────────────────────────────

@app.get("/api/automation/status", tags=["Automation"])
async def automation_status(current_user=Depends(get_current_user)):
    return get_scheduler_status()

@app.post("/api/automation/trigger", tags=["Automation"])
async def trigger_automation(
    body: AutomationRequest,
    current_user=Depends(require_role("admin", "sales_manager")),
):
    return trigger_automation_manually(body.automation_type)


# ── Products ──────────────────────────────────────────────────────────────────

@app.get("/api/products", tags=["Products"])
async def list_products(limit: int = 200, current_user=Depends(get_current_user)):
    return products_db.list_all(limit=limit)

@app.post("/api/products", tags=["Products"])
async def create_product(data: Dict[str, Any] = Body(...), current_user=Depends(get_current_user)):
    return products_db.create(data)

@app.put("/api/products/{product_id}", tags=["Products"])
async def update_product(product_id: str, data: Dict[str, Any] = Body(...), current_user=Depends(get_current_user)):
    return products_db.update(product_id, data)

@app.delete("/api/products/{product_id}", tags=["Products"])
async def delete_product(product_id: str, current_user=Depends(require_role("admin"))):
    return {"deleted": products_db.delete(product_id)}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "backend.main:app",
        host=settings.app_host,
        port=settings.app_port,
        reload=settings.app_env == "development",
    )
