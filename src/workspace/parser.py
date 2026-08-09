import csv
from datetime import datetime

def parse_csv(file_path):
    try:
        with open(file_path, 'r') as f:
            reader = csv.reader(f)
            totals = {}
            for row in reader:
                if len(row) < 3:
                    print(f"Row skipped: insufficient columns ({len(row)}).")
                    continue
                try:
                    date_str = row[0]
                    region = row[1]
                    amount = float(row[2])
                except ValueError as e:
                    print(f"Row skipped: invalid value ({row[2]}). Error: {e}")
                    continue
                try:
                    datetime.strptime(date_str, '%Y-%m-%d')
                    month = datetime.strptime(date_str, '%Y-%m-%d').strftime('%Y-%m')
                except ValueError as e:
                    print(f"Row skipped: invalid date ({date_str}). Error: {e}")
                    continue
                key = (month, region)
                totals[key] = totals.get(key, 0) + amount
        return totals
    except FileNotFoundError:
        print(f"Error: File {file_path} not found.")
        return {}
    except Exception as e:
        print(f"Unexpected error: {e}")
        return {}