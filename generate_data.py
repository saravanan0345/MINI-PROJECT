"""Generate a deterministic synthetic donation dataset."""
from pathlib import Path
import pandas as pd

OUTPUT = Path(__file__).parent / "data" / "donations.csv"


def generate_data() -> pd.DataFrame:
    records = []
    campaigns = ["Clean Water", "School Supplies", "Community Clinic", "Food Relief", "Green Spaces"]
    for index in range(1, 121):
        donor_type = "corporate" if index % 7 == 0 else "individual"
        campaign = campaigns[(index * 3 + index // 5) % len(campaigns)]
        month = ((index - 1) // 10) + 1
        day = ((index * 7) % 28) + 1
        year = 2025
        amount = (500 + (index * 137) % 9500)
        if donor_type == "corporate":
            amount *= 3
        records.append({
            "donation_id": f"DON-{index:04d}",
            "donor_ref": f"DNR-{index:04d}",
            "campaign": campaign,
            "donation_date": f"{year}-{month:02d}-{day:02d}",
            "amount": float(amount),
            "donor_type": donor_type,
            "first_time": "yes" if index % 3 != 0 else "no",
        })
    return pd.DataFrame(records)


if __name__ == "__main__":
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    generate_data().to_csv(OUTPUT, index=False)
    print(f"Generated {len(generate_data())} records in {OUTPUT}")
