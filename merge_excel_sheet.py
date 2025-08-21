import os
import pandas as pd
import glob
from datetime import datetime

def merge_excel_files(input_folder, output_folder):
    """
    Merge all Excel files from input folder into a single file in output folder
    """
    
    # Create output directory if it doesn't exist
    os.makedirs(output_folder, exist_ok=True)
    
    # Find all Excel files
    excel_patterns = [
        os.path.join(input_folder, '*.xlsx'),
        os.path.join(input_folder, '*.xls')
    ]
    
    excel_files = []
    for pattern in excel_patterns:
        excel_files.extend(glob.glob(pattern))
    
    if not excel_files:
        print("No Excel files found in the input directory!")
        return
    
    print(f"Found {len(excel_files)} Excel files to merge...")
    
    # List to store all dataframes
    all_dataframes = []
    failed_files = []
    
    # Process each file
    for i, file_path in enumerate(excel_files, 1):
        try:
            print(f"Processing file {i}/{len(excel_files)}: {os.path.basename(file_path)}")
            
            # Read the Excel file
            df = pd.read_excel(file_path)
            
            # Add a column to track source file (optional)
            df['source_file'] = os.path.basename(file_path)
            
            all_dataframes.append(df)
            
        except Exception as e:
            print(f"Error reading {file_path}: {str(e)}")
            failed_files.append(file_path)
    
    if not all_dataframes:
        print("No files could be processed successfully!")
        return
    
    # Merge all dataframes
    print("Merging all data...")
    merged_df = pd.concat(all_dataframes, ignore_index=True, sort=False)
    
    # Generate output filename with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_filename = f"merged_excel_files_{timestamp}.xlsx"
    output_path = os.path.join(output_folder, output_filename)
    
    # Save merged data
    merged_df.to_excel(output_path, index=False)
    
    # Print summary
    print(f"\n✅ Merge completed successfully!")
    print(f"📊 Total rows in merged file: {len(merged_df)}")
    print(f"📁 Output saved to: {output_path}")
    
    if failed_files:
        print(f"\n⚠️  Failed to process {len(failed_files)} files:")
        for file in failed_files:
            print(f"   - {os.path.basename(file)}")

# Usage
if __name__ == "__main__":
    input_folder = "Merge"    # Change this to your input folder path
    output_folder = "output_folder"  # Change this to your output folder path
    
    merge_excel_files(input_folder, output_folder)
