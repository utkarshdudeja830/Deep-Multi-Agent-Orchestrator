import csv
from datetime import datetime
from collections import defaultdict
from typing import Dict, List, Tuple, Optional


def parse_csv_to_monthly_totals(csv_path: str) -> Dict[str, Dict[str, float]]:
    """
    Parse a CSV file with (date, region, amount) rows and return totals per month per region.
    
    Args:
        csv_path: Path to the CSV file
        
    Returns:
        Dictionary with structure: {month: {region: total_amount}}
        Month format: "YYYY-MM"
        
    Handles malformed rows gracefully by skipping them.
    """
    monthly_totals: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
    
    try:
        with open(csv_path, 'r', newline='', encoding='utf-8') as csvfile:
            reader = csv.reader(csvfile)
            
            # Skip header row if present
            try:
                first_row = next(reader)
                # Check if this looks like a header row
                if len(first_row) >= 3 and first_row[0].lower() in ['date', 'DATE', 'Date']:
                    pass  # Skip header
            except StopIteration:
                pass
            
            for row_num, row in enumerate(reader, start=2):  # Start at 2 since row 1 is header
                try:
                    # Validate row has enough columns
                    if len(row) < 3:
                        continue  # Skip malformed rows
                    
                    date_str, region, amount_str = row[:3]
                    
                    # Clean and validate date
                    date_str = date_str.strip()
                    if not date_str:
                        continue
                    
                    # Try to parse the date
                    try:
                        # Try common date formats
                        for date_format in ['%Y-%m-%d', '%m/%d/%Y', '%d/%m/%Y', '%Y/%m/%d', '%d-%m-%Y']:
                            try:
                                parsed_date = datetime.strptime(date_str, date_format)
                                month_key = parsed_date.strftime('%Y-%m')
                                break
                            except ValueError:
                                continue
                        else:
                            # If no format worked, try ISO format as fallback
                            try:
                                parsed_date = datetime.fromisoformat(date_str)
                                month_key = parsed_date.strftime('%Y-%m')
                            except ValueError:
                                continue  # Skip rows with unparseable dates
                    except Exception:
                        continue
                    
                    # Clean and validate region
                    region = region.strip()
                    if not region:
                        continue
                    
                    # Clean and validate amount
                    amount_str = amount_str.strip()
                    try:
                        amount = float(amount_str)
                    except ValueError:
                        continue  # Skip rows with invalid amounts
                    
                    # Add to totals
                    monthly_totals[month_key][region] += amount
                    
                except Exception:
                    # Skip any row that causes an unexpected error
                    continue
                    
    except FileNotFoundError:
        raise FileNotFoundError(f"CSV file not found: {csv_path}")
    except Exception as e:
        raise RuntimeError(f"Error reading CSV file: {e}")
    
    # Convert defaultdict to regular dict for cleaner output
    result = {month: dict(regions) for month, regions in monthly_totals.items()}
    return result


def parse_csv_to_monthly_totals_simple(csv_path: str) -> Dict[str, Dict[str, float]]:
    """
    Simplified version that assumes well-formed CSV with (date, region, amount) columns.
    
    Args:
        csv_path: Path to the CSV file
        
    Returns:
        Dictionary with structure: {month: {region: total_amount}}
        Month format: "YYYY-MM"
        
    Handles malformed rows gracefully by skipping them.
    """
    monthly_totals: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
    
    try:
        with open(csv_path, 'r', newline='', encoding='utf-8') as csvfile:
            reader = csv.reader(csvfile)
            
            # Skip header row if present
            try:
                first_row = next(reader)
                if len(first_row) >= 3 and first_row[0].lower() in ['date', 'DATE', 'Date']:
                    pass  # Skip header
            except StopIteration:
                pass
            
            for row_num, row in enumerate(reader, start=2):
                try:
                    # Validate row has enough columns
                    if len(row) < 3:
                        continue
                    
                    date_str, region, amount_str = row[:3]
                    
                    # Clean inputs
                    date_str = date_str.strip()
                    region = region.strip()
                    amount_str = amount_str.strip()
                    
                    # Skip empty values
                    if not date_str or not region or not amount_str:
                        continue
                    
                    # Parse date
                    try:
                        parsed_date = datetime.strptime(date_str, '%Y-%m-%d')
                        month_key = parsed_date.strftime('%Y-%m')
                    except ValueError:
                        try:
                            parsed_date = datetime.strptime(date_str, '%m/%d/%Y')
                            month_key = parsed_date.strftime('%Y-%m')
                        except ValueError:
                            continue
                    
                    # Parse amount
                    try:
                        amount = float(amount_str)
                    except ValueError:
                        continue
                    
                    # Add to totals
                    monthly_totals[month_key][region] += amount
                    
                except Exception:
                    continue
                    
    except FileNotFoundError:
        raise FileNotFoundError(f"CSV file not found: {csv_path}")
    
    return {month: dict(regions) for month, regions in monthly_totals.items()}


if __name__ == "__main__":
    # Test with sample data
    import tempfile
    import os
    
    # Create test CSV
    test_csv = """date,region,amount
2024-01-15,North,100.50
2024-01-20,South,200.75
2024-02-05,North,150.25
2024-02-10,South,175.00
2024-02-15,East,300.00
2024-03-01,North,invalid
2024-03-05,South,225.50
2024-03-10,East,125.75
malformed,row,only
2024-03-15,West,500.00
"""
    
    # Write test CSV to temp file
    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
        f.write(test_csv)
        test_csv_path = f.name
    
    try:
        # Test the function
        result = parse_csv_to_monthly_simple(test_csv_path)
        print("Monthly totals per region:")
        for month, regions in sorted(result.items()):
            print(f"\n{month}:")
            for region, total in sorted(regions.items()):
                print(f"  {region}: {total:.2f}")
    finally:
        os.unlink(test_csv_path)
