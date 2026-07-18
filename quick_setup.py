"""
Quick setup script: Creates demo user and seeds sample data
Run: python quick_setup.py
"""
import requests
import json

API = "http://localhost:8000/api"

print("SalesGenieAI Quick Setup\n")

# Create demo user
print("1. Creating demo user...")
demo_user = {
    "email": "demo@salesgenie.ai",
    "password": "demo123",
    "full_name": "Demo User",
    "role": "admin",
    "company": "SalesGenie Demo"
}

try:
    response = requests.post(f"{API}/auth/register", json=demo_user, timeout=10)
    if response.status_code in [200, 201]:
        print("    Demo user created successfully!")
        data = response.json()
        token = data.get("access_token")
        print(f"   Email: {demo_user['email']}")
        print(f"   Password: {demo_user['password']}")
    elif response.status_code == 400 and "already exists" in response.text.lower():
        print("    Demo user already exists. Trying to login...")
        login_response = requests.post(f"{API}/auth/login", json={
            "email": demo_user["email"],
            "password": demo_user["password"]
        }, timeout=10)
        if login_response.status_code == 200:
            token = login_response.json().get("access_token")
            print("    Logged in successfully!")
        else:
            print(f"    Login failed: {login_response.text}")
            token = None
    else:
        print(f"    Failed to create user: {response.status_code}")
        print(f"   Response: {response.text}")
        token = None
except Exception as e:
    print(f"    Error: {e}")
    token = None

# Seed sample data if we have a token
if token:
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    
    print("\n2. Creating sample customers...")
    customers = [
        {
            "name": "Acme Corporation",
            "email": "contact@acme.com",
            "phone": "+1-555-0101",
            "company": "Acme Corp",
            "segment": "VIP",
            "total_revenue": 125000,
            "status": "active"
        },
        {
            "name": "Tech Innovations Ltd",
            "email": "hello@techinnovations.com",
            "phone": "+1-555-0102",
            "company": "Tech Innovations",
            "segment": "Premium",
            "total_revenue": 85000,
            "status": "active"
        },
        {
            "name": "Global Traders Inc",
            "email": "info@globaltraders.com",
            "phone": "+1-555-0103",
            "company": "Global Traders",
            "segment": "Regular",
            "total_revenue": 42000,
            "status": "active"
        }
    ]
    
    for customer in customers:
        try:
            resp = requests.post(f"{API}/customers", json=customer, headers=headers, timeout=10)
            if resp.status_code in [200, 201]:
                print(f"      Created: {customer['name']}")
            else:
                print(f"      Skipped: {customer['name']} ({resp.status_code})")
        except Exception as e:
            print(f"      Error creating {customer['name']}: {e}")
    
    print("\n3. Creating sample leads...")
    leads = [
        {
            "name": "Sarah Johnson",
            "email": "sarah.johnson@startup.com",
            "phone": "+1-555-0201",
            "company": "Startup Ventures",
            "stage": "qualified",
            "estimated_value": 50000,
            "source": "website"
        },
        {
            "name": "Michael Chen",
            "email": "m.chen@enterprise.com",
            "phone": "+1-555-0202",
            "company": "Enterprise Solutions",
            "stage": "proposal",
            "estimated_value": 150000,
            "source": "referral"
        }
    ]
    
    for lead in leads:
        try:
            resp = requests.post(f"{API}/leads", json=lead, headers=headers, timeout=10)
            if resp.status_code in [200, 201]:
                print(f"      Created: {lead['name']}")
            else:
                print(f"      Skipped: {lead['name']} ({resp.status_code})")
        except Exception as e:
            print(f"      Error creating {lead['name']}: {e}")

print("\n" + "="*60)
print("Setup Complete!")
print("="*60)
print("\nAccess Your Application:")
print(f"   Login Page: http://localhost:8000/app/login.html")
print(f"   Dashboard: http://localhost:8000/app/dashboard.html")
print(f"   API Docs: http://localhost:8000/api/docs")
print("\nDemo Credentials:")
print(f"   Email: {demo_user['email']}")
print(f"   Password: {demo_user['password']}")
print("\nTip: Open http://localhost:8000/app/login.html in your browser!")
print("="*60)
