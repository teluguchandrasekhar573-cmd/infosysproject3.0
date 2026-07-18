import os
import sys
import random
from datetime import datetime, timedelta, timezone

# Add parent directory to path so we can import backend modules
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from backend.firebase_config import initialize_firebase, get_firestore, Collections

# Initialize Firebase
initialize_firebase()
db = get_firestore()

print("Firebase initialized successfully. Starting data seeding...")

# 1. Seed Products
products = [
    {"id": "prod_enterprise", "name": "Enterprise Suite License", "price": 5000.0, "category": "Software", "is_deleted": False},
    {"id": "prod_pro", "name": "Professional Plan subscription", "price": 1200.0, "category": "Software", "is_deleted": False},
    {"id": "prod_starter", "name": "Starter Plan subscription", "price": 299.0, "category": "Software", "is_deleted": False},
    {"id": "prod_integration", "name": "Custom System Integration", "price": 2500.0, "category": "Service", "is_deleted": False},
    {"id": "prod_support", "name": "Dedicated Support Retainer", "price": 800.0, "category": "Service", "is_deleted": False},
]

print("Seeding products...")
for prod in products:
    db.collection(Collections.PRODUCTS).document(prod["id"]).set(prod)

# 2. Generate Random Customers
industries = ["Technology", "Healthcare", "Finance", "Education", "Retail", "Manufacturing", "Real Estate"]
companies = ["Acme Corp", "Globex", "Initech", "Umbrella Corp", "Stark Industries", "Hooli", "Soylent Corp", "Veer Ltd", "Nexus Inc", "Apex Holdings"]
first_names = ["James", "Mary", "John", "Patricia", "Robert", "Jennifer", "Michael", "Linda", "William", "Elizabeth", "David", "Barbara", "Richard", "Susan", "Joseph"]
last_names = ["Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia", "Miller", "Davis", "Rodriguez", "Martinez", "Hernandez", "Lopez", "Gonzalez"]

print("Seeding customers...")
customer_ids = []
for i in range(1, 51):
    c_id = f"cust_{i}"
    name = f"{random.choice(first_names)} {random.choice(last_names)}"
    email = f"{name.lower().replace(' ', '.')}@example.com"
    phone = f"+1-555-{random.randint(100, 999)}-{random.randint(1000, 9999)}"
    company = f"{random.choice(companies)} {random.choice(['Group', 'LLC', 'Inc'])}"
    industry = random.choice(industries)
    
    total_orders = random.randint(1, 30)
    total_revenue = round(total_orders * random.choice([299.0, 800.0, 1200.0]) * random.uniform(0.9, 1.1), 2)
    avg_order_value = round(total_revenue / total_orders, 2)
    days_since_signup = random.randint(30, 365)
    days_since_last_purchase = random.randint(1, 120)
    
    cust_data = {
        "id": c_id,
        "name": name,
        "email": email,
        "phone": phone,
        "company": company,
        "industry": industry,
        "total_orders": total_orders,
        "total_revenue": total_revenue,
        "avg_order_value": avg_order_value,
        "support_tickets": random.randint(0, 5),
        "login_frequency": random.randint(1, 30), # times per month
        "email_open_rate": round(random.uniform(10.0, 95.0), 1),
        "days_since_signup": days_since_signup,
        "days_since_last_purchase": days_since_last_purchase,
        "product_categories_count": random.randint(1, 3),
        "age": random.randint(22, 65),
        "status": "active",
        "segment": random.choice(["VIP", "Premium", "Regular", "New"]),
        "is_deleted": False,
        "created_at": (datetime.now(timezone.utc) - timedelta(days=days_since_signup)).isoformat(),
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    db.collection(Collections.CUSTOMERS).document(c_id).set(cust_data)
    customer_ids.append(c_id)

# 3. Generate Random Leads
print("Seeding leads...")
stages = ["new", "contacted", "qualified", "proposal", "negotiation", "converted", "lost"]
for i in range(1, 51):
    l_id = f"lead_{i}"
    name = f"{random.choice(first_names)} {random.choice(last_names)}"
    email = f"{name.lower().replace(' ', '.')}@leadexample.com"
    phone = f"+1-555-{random.randint(100, 999)}-{random.randint(1000, 9999)}"
    company = f"{random.choice(companies)} {random.choice(['Systems', 'Solutions', 'Co'])}"
    industry = random.choice(industries)
    status = random.choice(stages)
    
    lead_data = {
        "id": l_id,
        "name": name,
        "email": email,
        "phone": phone,
        "company": company,
        "industry": industry,
        "company_size": random.choice([10, 50, 100, 500, 1000]),
        "industry_score": random.randint(1, 10),
        "budget_range": random.choice([1000, 5000, 15000, 50000]),
        "engagement_score": random.randint(1, 100),
        "email_opens": random.randint(0, 15),
        "website_visits": random.randint(0, 25),
        "demo_requested": random.choice([True, False]),
        "referral_source_score": random.randint(1, 5),
        "days_in_pipeline": random.randint(1, 60),
        "followup_count": random.randint(0, 8),
        "status": status,
        "is_deleted": False,
        "created_at": (datetime.now(timezone.utc) - timedelta(days=random.randint(1, 60))).isoformat(),
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    db.collection(Collections.LEADS).document(l_id).set(lead_data)

# 4. Generate Sales History (Daily Time Series spanning 120 days)
print("Seeding sales history...")
base_date = datetime.now(timezone.utc) - timedelta(days=120)
for day in range(120):
    current_date = base_date + timedelta(days=day)
    # Generate 1 to 4 sales per day
    num_sales = random.randint(1, 4)
    for s_idx in range(num_sales):
        sale_id = f"sale_{day}_{s_idx}"
        prod = random.choice(products)
        amount = round(prod["price"] * random.uniform(0.85, 1.15), 2)
        
        sale_data = {
            "id": sale_id,
            "sale_date": current_date.isoformat(),
            "amount": amount,
            "customer_id": random.choice(customer_ids),
            "product_id": prod["id"],
            "status": "completed",
            "is_deleted": False,
            "created_at": current_date.isoformat(),
            "updated_at": current_date.isoformat(),
        }
        db.collection(Collections.SALES).document(sale_id).set(sale_data)

print("Data seeding completed successfully!")
