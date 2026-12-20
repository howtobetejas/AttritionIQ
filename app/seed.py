"""Seed demo data: python -m app.seed [N]"""
import sys; sys.path.insert(0, "src")
import pandas as pd
from sqlalchemy import select, func
from app import core
from app.db import Base, engine, SessionLocal
from app.models import Employee, Prediction, Organization
from app.schemas import EmployeeIn
from generate_data import generate

def main(n=500):
    Base.metadata.create_all(engine); bundle = core.load_bundle("models/model.joblib")
    df = generate(n=n, seed=7).drop(columns="attrition")
    with SessionLocal() as db:
        if db.scalar(select(func.count(Employee.id))): print("DB already has data; skipping"); return
        org = db.scalar(select(Organization).where(Organization.slug == "demo-organization"))
        if org is None:
            org = Organization(name="Demo Organization", slug="demo-organization"); db.add(org); db.flush()
        emps = []
        for i, rec in enumerate(df.to_dict("records")):
            e = Employee(**EmployeeIn(external_id=f"E{i+1:04d}", **rec).model_dump(), organization_id=org.id); db.add(e); emps.append(e)
        db.flush(); res = core.predict_frame(bundle, pd.DataFrame([{c: getattr(e, c) for c in ["gender", *core.FEATURES]} for e in emps]))
        for e, r in zip(emps, res):
            db.add(Prediction(employee_id=e.id, risk=r["risk"], band=r["band"], flagged=r["flagged"], model_version=r["model_version"],
                              drivers=r["drivers"], recommendations=r["recommendations"]))
        db.commit(); print(f"Seeded {n} employees with predictions")

if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 500)
