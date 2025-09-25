import pandas as pd
import numpy as np
from datetime import datetime
import os
import sys
from pathlib import Path

# Optional imports for enhanced features
try:
    import matplotlib.pyplot as plt
    import seaborn as sns

    PLOTTING_AVAILABLE = True
except ImportError:
    PLOTTING_AVAILABLE = False
    print("Warning: matplotlib/seaborn not available. Charts will be skipped.")


def create_sample_data():
    """
    Create a sample CSV file for demonstration purposes.
    This function generates realistic sales data with multiple products,
    dates, quantities, and unit prices.
    """
    print("Creating sample sales data CSV file...")

    # Generate sample data
    np.random.seed(42)  # For reproducible results

    # Product information
    products = ['Laptop Pro', 'Wireless Mouse', 'Keyboard Mechanical',
                'Monitor 27"', 'USB Cable', 'Webcam HD', 'Headphones',
                'Tablet 10"', 'Phone Case', 'Charger']

    # Generate random sales data
    n_records = 500
    sample_data = []

    for _ in range(n_records):
        product = np.random.choice(products)

        # Different price ranges for different products
        if 'Laptop' in product:
            unit_price = np.random.uniform(800, 1500)
        elif 'Monitor' in product:
            unit_price = np.random.uniform(200, 600)
        elif 'Tablet' in product:
            unit_price = np.random.uniform(300, 800)
        else:
            unit_price = np.random.uniform(10, 150)

        quantity = np.random.randint(1, 10)
        sale_date = pd.date_range('2024-01-01', '2024-12-31', periods=365)[np.random.randint(0, 365)]

        sample_data.append({
            'Date': sale_date.strftime('%Y-%m-%d'),
            'Product': product,
            'Quantity': quantity,
            'Unit_Price': round(unit_price, 2),
            'Customer_ID': f'CUST{np.random.randint(1000, 9999)}',
            'Sales_Rep': np.random.choice(['Alice Johnson', 'Bob Smith', 'Carol Williams', 'David Brown'])
        })

    # Create DataFrame and save to CSV
    sample_df = pd.DataFrame(sample_data)
    sample_df.to_csv('sample_sales_data.csv', index=False)
    print(f"✅ Created sample_sales_data.csv with {len(sample_data)} records")
    return 'sample_sales_data.csv'


def validate_csv_structure(df):
    """
    Validate that the CSV has the required columns for processing.

    Args:
        df (pandas.DataFrame): The loaded DataFrame to validate

    Returns:
        bool: True if valid, False otherwise
    """
    required_columns = ['Product', 'Quantity', 'Unit_Price']

    print("🔍 Validating CSV structure...")

    # Check if required columns exist
    missing_columns = [col for col in required_columns if col not in df.columns]

    if missing_columns:
        print(f"❌ Error: Missing required columns: {missing_columns}")
        print(f"Available columns: {list(df.columns)}")
        return False

    # Check for numeric columns
    if not pd.api.types.is_numeric_dtype(df['Quantity']):
        print("❌ Error: 'Quantity' column must contain numeric values")
        return False

    if not pd.api.types.is_numeric_dtype(df['Unit_Price']):
        print("❌ Error: 'Unit_Price' column must contain numeric values")
        return False

    print("✅ CSV structure validation passed")
    return True


def load_and_clean_data(csv_file_path):
    """
    Load CSV file and perform initial data cleaning.

    Args:
        csv_file_path (str): Path to the CSV file

    Returns:
        pandas.DataFrame: Cleaned DataFrame ready for analysis
    """
    print(f"📂 Loading data from: {csv_file_path}")

    try:
        # Load CSV file with error handling
        df = pd.read_csv(csv_file_path)
        print(f"✅ Successfully loaded {len(df)} records")

    except FileNotFoundError:
        print(f"❌ Error: File '{csv_file_path}' not found")
        return None
    except pd.errors.EmptyDataError:
        print(f"❌ Error: File '{csv_file_path}' is empty")
        return None
    except Exception as e:
        print(f"❌ Error loading file: {str(e)}")
        return None

    # Validate CSV structure
    if not validate_csv_structure(df):
        return None

    print("🧹 Cleaning and preprocessing data...")

    # Display basic information about the dataset
    print(f"📊 Dataset shape: {df.shape}")
    print(f"📋 Columns: {list(df.columns)}")

    # Check for missing values
    missing_values = df.isnull().sum()
    if missing_values.any():
        print("⚠️  Missing values found:")
        for col, missing in missing_values[missing_values > 0].items():
            print(f"   - {col}: {missing} missing values")

    # Clean the data
    # 1. Remove rows with missing critical values
    initial_rows = len(df)
    df = df.dropna(subset=['Product', 'Quantity', 'Unit_Price'])

    if len(df) < initial_rows:
        print(f"🗑️  Removed {initial_rows - len(df)} rows with missing critical data")

    # 2. Remove rows with zero or negative quantities/prices
    df = df[(df['Quantity'] > 0) & (df['Unit_Price'] > 0)]

    # 3. Clean product names (remove extra whitespace, standardize case)
    df['Product'] = df['Product'].str.strip().str.title()

    # 4. Ensure numeric columns are properly typed
    df['Quantity'] = pd.to_numeric(df['Quantity'], errors='coerce')
    df['Unit_Price'] = pd.to_numeric(df['Unit_Price'], errors='coerce')

    # Remove any rows that couldn't be converted to numeric
    df = df.dropna(subset=['Quantity', 'Unit_Price'])

    print(f"✅ Data cleaning complete. Final dataset: {len(df)} records")

    return df


def calculate_revenue_metrics(df):
    """
    Calculate comprehensive revenue metrics per product.

    Args:
        df (pandas.DataFrame): Cleaned sales data

    Returns:
        pandas.DataFrame: Revenue analysis results
    """
    print("💰 Calculating revenue metrics...")

    # Calculate revenue per transaction
    df['Revenue'] = df['Quantity'] * df['Unit_Price']

    # Group by product and calculate various metrics
    revenue_analysis = df.groupby('Product').agg({
        'Revenue': ['sum', 'mean', 'count'],  # Total, average, transaction count
        'Quantity': ['sum', 'mean'],  # Total quantity, average quantity per sale
        'Unit_Price': ['mean', 'min', 'max']  # Average, min, max unit price
    }).round(2)

    # Flatten column names for easier handling
    revenue_analysis.columns = [
        'Total_Revenue', 'Avg_Revenue_Per_Sale', 'Number_of_Sales',
        'Total_Quantity_Sold', 'Avg_Quantity_Per_Sale',
        'Avg_Unit_Price', 'Min_Unit_Price', 'Max_Unit_Price'
    ]

    # Reset index to make Product a regular column
    revenue_analysis = revenue_analysis.reset_index()

    # Calculate additional metrics
    revenue_analysis['Revenue_Per_Unit'] = (
            revenue_analysis['Total_Revenue'] / revenue_analysis['Total_Quantity_Sold']
    ).round(2)

    # Calculate percentage of total revenue
    total_revenue = revenue_analysis['Total_Revenue'].sum()
    revenue_analysis['Revenue_Percentage'] = (
        (revenue_analysis['Total_Revenue'] / total_revenue * 100).round(2)
    )

    # Sort by total revenue (descending)
    revenue_analysis = revenue_analysis.sort_values('Total_Revenue', ascending=False)

    print(f"✅ Revenue analysis complete for {len(revenue_analysis)} products")
    print(f"💵 Total revenue across all products: ${total_revenue:,.2f}")

    return revenue_analysis


def create_summary_statistics(df, revenue_df):
    """
    Create summary statistics for the executive summary.

    Args:
        df (pandas.DataFrame): Original sales data
        revenue_df (pandas.DataFrame): Revenue analysis results

    Returns:
        dict: Summary statistics
    """
    print("📈 Generating summary statistics...")

    summary = {
        'total_revenue': revenue_df['Total_Revenue'].sum(),
        'total_transactions': len(df),
        'total_products': len(revenue_df),
        'avg_transaction_value': df['Revenue'].mean(),
        'top_product': revenue_df.iloc[0]['Product'],
        'top_product_revenue': revenue_df.iloc[0]['Total_Revenue'],
        'date_range': f"{df['Date'].min()} to {df['Date'].max()}" if 'Date' in df.columns else 'N/A'
    }

    return summary


def export_to_excel(revenue_df, original_df, output_filename='sales_revenue_analysis.xlsx'):
    """
    Export the revenue analysis to a professionally formatted Excel file.

    Args:
        revenue_df (pandas.DataFrame): Revenue analysis results
        original_df (pandas.DataFrame): Original sales data
        output_filename (str): Name of the output Excel file
    """
    print(f"📊 Exporting results to Excel: {output_filename}")

    try:
        # Create Excel writer object
        with pd.ExcelWriter(output_filename, engine='openpyxl') as writer:

            # Sheet 1: Revenue Analysis Summary
            revenue_df.to_excel(writer, sheet_name='Revenue Analysis', index=False)

            # Sheet 2: Raw Data (first 1000 rows to avoid performance issues)
            sample_size = min(1000, len(original_df))
            original_df.head(sample_size).to_excel(writer, sheet_name='Raw Data Sample', index=False)

            # Sheet 3: Executive Summary
            summary_stats = create_summary_statistics(original_df, revenue_df)

            summary_df = pd.DataFrame([
                ['Total Revenue', f"${summary_stats['total_revenue']:,.2f}"],
                ['Total Transactions', f"{summary_stats['total_transactions']:,}"],
                ['Number of Products', f"{summary_stats['total_products']:,}"],
                ['Average Transaction Value', f"${summary_stats['avg_transaction_value']:,.2f}"],
                ['Top Performing Product', summary_stats['top_product']],
                ['Top Product Revenue', f"${summary_stats['top_product_revenue']:,.2f}"],
                ['Data Date Range', summary_stats['date_range']],
                ['Report Generated', datetime.now().strftime('%Y-%m-%d %H:%M:%S')]
            ], columns=['Metric', 'Value'])

            summary_df.to_excel(writer, sheet_name='Executive Summary', index=False)

            # Access the workbook and worksheets for formatting
            workbook = writer.book

            # Format the Revenue Analysis sheet
            revenue_sheet = workbook['Revenue Analysis']

            # Auto-adjust column widths
            for column in revenue_sheet.columns:
                max_length = 0
                column_letter = column[0].column_letter

                for cell in column:
                    try:
                        if len(str(cell.value)) > max_length:
                            max_length = len(str(cell.value))
                    except:
                        pass

                adjusted_width = min(max_length + 2, 50)  # Cap at 50 characters
                revenue_sheet.column_dimensions[column_letter].width = adjusted_width

            # Format headers
            from openpyxl.styles import Font, PatternFill, Alignment

            header_font = Font(bold=True, color='FFFFFF')
            header_fill = PatternFill(start_color='366092', end_color='366092', fill_type='solid')

            for cell in revenue_sheet[1]:
                cell.font = header_font
                cell.fill = header_fill
                cell.alignment = Alignment(horizontal='center')

            # Format currency columns
            from openpyxl.styles import NamedStyle

            currency_style = NamedStyle(name='currency')
            currency_style.number_format = '"$"#,##0.00'

            # Apply currency formatting to relevant columns
            currency_columns = ['B', 'C', 'F', 'G', 'H', 'I']  # Adjust based on your column layout

            for col_letter in currency_columns:
                for row in range(2, len(revenue_df) + 2):
                    cell = revenue_sheet[f'{col_letter}{row}']
                    cell.style = currency_style

        print(f"✅ Excel file '{output_filename}' created successfully!")

        # Display file information
        file_size = os.path.getsize(output_filename) / 1024  # Size in KB
        print(f"📁 File size: {file_size:.1f} KB")

        return True

    except Exception as e:
        print(f"❌ Error creating Excel file: {str(e)}")
        return False


def create_visualizations(revenue_df, output_dir='charts'):
    """
    Create visualizations of the revenue data (optional feature).

    Args:
        revenue_df (pandas.DataFrame): Revenue analysis results
        output_dir (str): Directory to save chart images
    """
    if not PLOTTING_AVAILABLE:
        print("⚠️  Skipping visualizations (matplotlib not available)")
        return

    print("📊 Creating visualizations...")

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Set style
    plt.style.use('seaborn-v0_8' if hasattr(plt.style, 'seaborn-v0_8') else 'default')

    # 1. Top 10 Products by Revenue (Bar Chart)
    plt.figure(figsize=(12, 8))
    top_10 = revenue_df.head(10)

    bars = plt.bar(range(len(top_10)), top_10['Total_Revenue'], color='steelblue', alpha=0.8)
    plt.xlabel('Product')
    plt.ylabel('Total Revenue ($)')
    plt.title('Top 10 Products by Total Revenue', fontsize=16, fontweight='bold')
    plt.xticks(range(len(top_10)), top_10['Product'], rotation=45, ha='right')

    # Add value labels on bars
    for i, bar in enumerate(bars):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2., height,
                 f'${height:,.0f}', ha='center', va='bottom')

    plt.tight_layout()
    plt.savefig(f'{output_dir}/top_products_revenue.png', dpi=300, bbox_inches='tight')
    plt.close()

    # 2. Revenue Distribution (Pie Chart)
    plt.figure(figsize=(10, 10))

    # Show top 8 products and group the rest as "Others"
    top_8 = revenue_df.head(8)
    others_revenue = revenue_df.iloc[8:]['Total_Revenue'].sum()

    if others_revenue > 0:
        pie_data = list(top_8['Total_Revenue']) + [others_revenue]
        pie_labels = list(top_8['Product']) + ['Others']
    else:
        pie_data = top_8['Total_Revenue']
        pie_labels = top_8['Product']

    colors = plt.cm.Set3(range(len(pie_data)))
    wedges, texts, autotexts = plt.pie(pie_data, labels=pie_labels, autopct='%1.1f%%',
                                       colors=colors, startangle=90)

    plt.title('Revenue Distribution by Product', fontsize=16, fontweight='bold')
    plt.axis('equal')

    plt.savefig(f'{output_dir}/revenue_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✅ Charts saved to '{output_dir}/' directory")


def main():
    """
    Main function that orchestrates the entire data processing pipeline.
    """
    print("🚀 Sales Data Revenue Calculator")
    print("=" * 50)

    # Configuration
    csv_file = 'sales_data.csv'  # Default input file name
    excel_output = 'sales_revenue_analysis.xlsx'

    # Check if input file exists, if not create sample data
    if not os.path.exists(csv_file):
        print(f"📄 Input file '{csv_file}' not found.")
        create_sample = input("Would you like to create sample data? (y/n): ").lower().strip()

        if create_sample in ['y', 'yes']:
            csv_file = create_sample_data()
        else:
            print("❌ No input file available. Exiting.")
            return

    # Step 1: Load and clean the data
    df = load_and_clean_data(csv_file)
    if df is None:
        print("❌ Failed to load data. Exiting.")
        return

    # Step 2: Calculate revenue metrics
    revenue_analysis = calculate_revenue_metrics(df)

    # Step 3: Display preview of results
    print("\n📋 Revenue Analysis Preview (Top 5 Products):")
    print(revenue_analysis[['Product', 'Total_Revenue', 'Number_of_Sales', 'Revenue_Percentage']].head())

    # Step 4: Export to Excel
    if export_to_excel(revenue_analysis, df, excel_output):
        print(f"\n✅ Analysis complete! Results saved to '{excel_output}'")
    else:
        print("\n❌ Failed to create Excel file")
        return

    # Step 5: Create visualizations (optional)
    create_viz = input("\nWould you like to create charts? (y/n): ").lower().strip()
    if create_viz in ['y', 'yes']:
        create_visualizations(revenue_analysis)

    # Final summary
    total_revenue = revenue_analysis['Total_Revenue'].sum()
    top_product = revenue_analysis.iloc[0]

    print(f"\n🎯 Key Insights:")
    print(f"   💰 Total Revenue: ${total_revenue:,.2f}")
    print(f"   🏆 Top Product: {top_product['Product']} (${top_product['Total_Revenue']:,.2f})")
    print(f"   📊 Products Analyzed: {len(revenue_analysis)}")
    print(f"   🧾 Total Transactions: {len(df):,}")

    print(f"\n📁 Output Files Created:")
    print(f"   📊 {excel_output}")
    if PLOTTING_AVAILABLE and create_viz in ['y', 'yes']:
        print(f"   📈 charts/top_products_revenue.png")
        print(f"   🥧 charts/revenue_distribution.png")


if __name__ == "__main__":
    # Install required packages if not available
    required_packages = ['pandas', 'openpyxl']

    missing_packages = []
    for package in required_packages:
        try:
            __import__(package)
        except ImportError:
            missing_packages.append(package)

    if missing_packages:
        print("❌ Missing required packages:")
        for package in missing_packages:
            print(f"   - {package}")
        print("\n💻 Install with: pip install " + " ".join(missing_packages))
        sys.exit(1)

    # Run the main program
    main()