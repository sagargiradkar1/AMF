import pandas as pd
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.chrome.options import Options
import time
import logging
import urllib.parse
import re
import requests
import os
from dotenv import load_dotenv
from datetime import datetime

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# 🔧 API RATE LIMITING CONFIGURATION
OPENAI_BATCH_SIZE = 10  # Reduced from 5 for better rate limiting
OPENAI_API_TIMEOUT = 60  # API timeout in seconds
API_CALL_DELAY_SECONDS = 5  # Delay between API calls (adjustable)
RATE_LIMIT_BACKOFF_SECONDS = 60  # Wait time when rate limited

# 🏭 MULTI-MANUFACTURER CONFIGURATION
MANUFACTURERS_ARRAY = [
    "WEIDMULLER",
    "SIEMENS",
    "POBCO",
    "HAMMOND",
    "SCHAEFERS",
    "SOLBERG",
    "PANDUIT",
    "KENDRICK TOOL & ENGINEERING CO., INC.",
    "DUFF NORTON",
    "MELTRIC"
]

class MultiManufacturerVerifier:
    def __init__(self, excel_file_path):
        self.excel_file_path = excel_file_path
        self.df = None
        self.driver = None
        self.output_file_path = None
        
        # OpenAI Configuration
        load_dotenv()
        self.openai_api_key = os.getenv("OPENAI_API_KEY")
        self.openai_base_url = "https://api.openai.com/v1/chat/completions"
        self.openai_session = requests.Session()
        
        # Batch processing queue
        self.openai_queue = []
        self.step5_queue = []  # For records that fail OpenAI processing
        
        # Multi-manufacturer tracking
        self.overall_stats = {
            'total_manufacturers': 0,
            'completed_manufacturers': 0,
            'total_records_processed': 0,
            'total_successful_verifications': 0,
            'start_time': None,
            'manufacturer_results': []
        }
        
        self.manufacturer_websites = {
            "SMC": "https://www.smcworld.com/en-jp",
            "WEIDMULLER": "https://www.weidmuller.com/en/",
            "SIEMENS": "https://www.siemens.com/global/en.html",
            "HARTING ELECTRONICS": "https://www.harting.com/en-US",
            "BALLUFF": "https://www.balluff.com/en-in",
            "NSK": "https://www.nsk.com/",
            "SKF": "https://www.skf.com/group",
            "CLARION": "https://www.clarionsafety.com",
            "RENOLD": "https://www.renold.com/",
            "ALLEN-BRADLEY": "https://www.rockwellautomation.com/en-us/search.html",
            "HAMMOND": "https://www.hammondmfg.com/",
            "PANDUIT": "https://www.panduit.com/en/",
            "SOLBERG": "https://www.solbergmfg.com/",
            "MELTRIC": "https://www.meltric.com/"
        }
        
        self.manufacturer_col = None

    def setup_driver(self):
        chrome_options = Options()
        chrome_options.add_argument("--headless")
        chrome_options.add_argument("--no-sandbox")
        chrome_options.add_argument("--disable-dev-shm-usage")
        chrome_options.add_argument("--window-size=1920,1080")
        chrome_options.add_argument("--log-level=3")
        chrome_options.add_argument("--disable-blink-features=AutomationControlled")
        chrome_options.add_experimental_option("excludeSwitches", ["enable-automation"])
        chrome_options.add_experimental_option('useAutomationExtension', False)
        chrome_options.add_argument("--user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36")

        try:
            self.driver = webdriver.Chrome(options=chrome_options)
            self.driver.execute_script("Object.defineProperty(navigator, 'webdriver', {get: () => undefined})")
            logging.info("Chrome driver initialized successfully")
        except Exception as e:
            logging.error(f"Failed to initialize Chrome driver: {e}")
            raise
    
    def get_manufacturer_record_count(self, df, manufacturer):
        """Dynamically calculate record count for a specific manufacturer"""
        if self.manufacturer_col:
            mask = (
                df[self.manufacturer_col]
                .astype(str)
                .str.replace(r"\s+", " ", regex=True)
                .str.strip()
                .str.upper()
                .str.contains(manufacturer.upper(), na=False)
            )
            return len(df[mask])
        return 0
    
    def load_and_filter_data(self, record_limit=None, allowed_manufacturers=None):
        try:
            self.df = pd.read_excel(self.excel_file_path)
            logging.info(f"Total records in file: {len(self.df)}")

            # Detect Manufacturer column
            if self.manufacturer_col is None:
                for col in self.df.columns:
                    col_clean = str(col).replace('\n', ' ').strip().lower()
                    if 'manufacturer' in col_clean and 'name' in col_clean:
                        self.manufacturer_col = col
                        break

            # Filter allowed manufacturers
            if allowed_manufacturers and self.manufacturer_col:
                pat = "|".join(re.escape(m.strip().upper()) for m in allowed_manufacturers)
                mask = (
                    self.df[self.manufacturer_col]
                    .astype(str)
                    .str.replace(r"\s+", " ", regex=True)
                    .str.strip()
                    .str.upper()
                    .str.contains(pat, na=False)
                )
                self.df = self.df[mask]
                logging.info(f"Filtered records for specific manufacturers: {len(self.df)}")

            # Limit to N records if specified
            if record_limit:
                self.df = self.df.head(record_limit)

            # Reset index to avoid out-of-bounds errors
            print(f"📊 Before index reset: Index range {self.df.index.min()} to {self.df.index.max()}")
            self.df.reset_index(drop=True, inplace=True)
            print(f"📊 After index reset: Index range {self.df.index.min()} to {self.df.index.max()}")

            logging.info(f"Processing {len(self.df)} records after filtering and index reset")

            # Column detection and setup
            self.detect_columns()
            self.add_openai_columns()

            return len(self.df) > 0

        except Exception as e:
            logging.error(f"Error loading data: {e}")
            return False
            
    def detect_columns(self):
        """Detect all required columns"""
        print("\n= COLUMN NAMES IN YOUR EXCEL =")
        for i, col in enumerate(self.df.columns):
            print(f"Column {i}: '{col}'")
        print("=========\n")

        # Detect other columns
        self.item_id_cols = []
        self.proposed_item_col = None
        self.object_name_col = None
        self.validated_col = None
        self.proposed_manuf_name_col = None

        for col in self.df.columns:
            col_clean = str(col).replace('\n', ' ').strip().lower()
            if 'proposed' in col_clean and 'manufacturer' in col_clean and 'name' in col_clean:
                self.proposed_manuf_name_col = col
            if 'proposed' in col_clean and 'manufacturer' in col_clean and 'item' in col_clean:
                self.proposed_item_col = col
            elif 'manufacturer' in col_clean and 'item' in col_clean and 'id' in col_clean:
                self.item_id_cols.append(col)
            elif 'proposed' in col_clean and 'item' in col_clean and col != self.proposed_manuf_name_col:
                if not self.proposed_item_col:
                    self.proposed_item_col = col
            elif 'object' in col_clean and 'name' in col_clean:
                self.object_name_col = col
            elif 'validated' in col_clean:
                self.validated_col = col

        # Fallback column detection
        if not self.manufacturer_col and len(self.df.columns) > 8:
            self.manufacturer_col = self.df.columns[8]
        if not self.validated_col and len(self.df.columns) > 9:
            self.validated_col = self.df.columns[9]
        if not self.proposed_item_col and len(self.df.columns) > 7:
            self.proposed_item_col = self.df.columns[7]
        if not self.item_id_cols and len(self.df.columns) > 3:
            self.item_id_cols = [self.df.columns[3], self.df.columns[1]]
        if not self.object_name_col and len(self.df.columns) > 1:
            self.object_name_col = self.df.columns[1]
        if not self.proposed_manuf_name_col and len(self.df.columns) > 11:
            self.proposed_manuf_name_col = str(self.df.columns[11]).replace('\n', ' ').strip()

        print(f"\n= DETECTED COLUMNS =")
        print(f"Manufacturer column: {self.manufacturer_col}")
        print(f"Item ID columns: {self.item_id_cols}")
        print(f"Proposed Item column: {self.proposed_item_col}")
        print(f"Object name column: {self.object_name_col}")
        print(f"Validated column: {self.validated_col}")
        print(f"Proposed Manufacturer Name column: {self.proposed_manuf_name_col}")
        print("========\n")

    def add_openai_columns(self):
        """Add required columns for OpenAI processing"""
        required_cols = [
            'Manufacturer Item Id Verified',
            'Proposed Manuf Item Id Verified',
            'Website_Verified',
            'Verification_Step',
            'Google Manuf Item ID',
            'Found Item Id using Text',
            'Found Item Id using OpenAI',
            'Search_URL_found using OpenAI',
            'Search_URL'
        ]

        for col in required_cols:
            if col not in self.df.columns:
                self.df[col] = ''

    # OpenAI Batch Processing Methods with Rate Limiting
    def create_batch_query_for_manufacturing(self, batch_records):
        """Create batch query for OpenAI with manufacturing component data"""
        print(f"🤖 Creating OpenAI batch prompt for {len(batch_records)} records")
        
        batch_context = []
        for i, record_data in enumerate(batch_records, 1):
            obj = str(record_data.get("Object Name", "")).strip()
            manuf_item_id = str(record_data.get("Manufacturer Item Id", "")).strip()
            text = str(record_data.get("Text", "")).strip()
            proposed_manuf = str(record_data.get("Proposed Manuf Name", "")).strip()
            
            print(f"   📝 Record {i}: {manuf_item_id} ({proposed_manuf})")
            
            record_info = f"RECORD {i}:"
            pieces = []
            if obj and obj != "nan": pieces.append(f"Product: {obj}")
            if proposed_manuf and proposed_manuf != "nan": pieces.append(f"Manufacturer: {proposed_manuf}")
            if manuf_item_id and manuf_item_id != "nan": pieces.append(f"Part Number: {manuf_item_id}")
            if text and text != "nan" and len(text) < 200:
                pieces.append(f"Description: {text}")
            
            batch_context.append(record_info + "\n" + "\n".join(pieces))
        
        context = "\n\n".join(batch_context)
        
        prompt = f"""
Find official manufacturer information for these {len(batch_records)} industrial components from their official websites:

{context}

For EACH record above, provide information in this EXACT format with clear separators:

=== RECORD 1 RESULTS ===
MANUFACTURER: [Official company name or NOT_FOUND]
ITEM_ID: [Official part/model number or NOT_FOUND]
ITEM_NAME: [Official product name or NOT_FOUND]
WEBSITE: [Direct product page URL or NOT_FOUND]
VALIDATION: [CONFIRMED/PARTIAL/NOT_FOUND]
========================

=== RECORD 2 RESULTS ===
MANUFACTURER: [Official company name or NOT_FOUND]
ITEM_ID: [Official part/model number or NOT_FOUND]
ITEM_NAME: [Official product name or NOT_FOUND]
WEBSITE: [Direct product page URL or NOT_FOUND]
VALIDATION: [CONFIRMED/PARTIAL/NOT_FOUND]
========================

Continue this exact format for all {len(batch_records)} records. Be precise and consistent with the separator lines.
Search official manufacturer websites only. If information cannot be verified, use "NOT_FOUND".
"""
        
        print(f"   📤 OpenAI batch prompt created: {len(prompt)} characters")
        return prompt

    def call_openai_api(self, prompt, retries=3):
        """Call OpenAI API with rate limiting and enhanced error handling"""
        if not self.openai_api_key:
            logging.error("OpenAI API key not found. Please set OPENAI_API_KEY environment variable.")
            return {"success": False, "error": "API key not found", "content": ""}

        headers = {
            "Authorization": f"Bearer {self.openai_api_key}",
            "Content-Type": "application/json"
        }
        
        body = {
            "model": "gpt-4o",
            "max_tokens": 2000,
            "temperature": 0.1,
            "top_p": 0.9,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a precise manufacturing data validator. "
                        "Search and provide verified information about industrial components "
                        "in the exact format requested. Use clear separators between records. "
                        "If information cannot be verified, mark as NOT_FOUND."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
        }

        print(f"🌐 Making OpenAI API call...")
        
        for attempt in range(retries):
            try:
                response = self.openai_session.post(
                    self.openai_base_url, 
                    headers=headers,
                    json=body, 
                    timeout=OPENAI_API_TIMEOUT
                )
                
                if response.status_code == 429:
                    # Exponential backoff for rate limits
                    wait_time = min(RATE_LIMIT_BACKOFF_SECONDS * (2 ** attempt), 300)  # Max 5 minutes
                    logging.warning(f"Rate-limited, sleeping {wait_time} seconds (attempt {attempt + 1})")
                    print(f"⏳ Rate limited, waiting {wait_time} seconds... (attempt {attempt + 1})")
                    time.sleep(wait_time)
                    continue
                    
                response.raise_for_status()
                content = response.json()["choices"][0]["message"]["content"]
                print(f"✅ OpenAI API call successful, response length: {len(content)} chars")
                
                # Rate limiting delay after successful call
                if API_CALL_DELAY_SECONDS > 0:
                    print(f"⏱️ Waiting {API_CALL_DELAY_SECONDS} seconds before next API call...")
                    time.sleep(API_CALL_DELAY_SECONDS)
                
                return {"success": True, "content": content}
                
            except requests.exceptions.RequestException as e:
                logging.warning(f"API attempt {attempt + 1}/{retries} failed: {e}")
                print(f"❌ API attempt {attempt + 1}/{retries} failed: {e}")
                time.sleep(2 ** attempt)
        
        print("❌ All OpenAI API retries failed")
        return {"success": False, "error": "All retries failed", "content": ""}

    def parse_openai_batch_response(self, response_text, expected_records):
        """Parse OpenAI batch response"""
        results = []
        
        print(f"🔍 Parsing OpenAI response for {expected_records} records...")
        
        # Strategy 1: Parse using enhanced separators
        record_sections = re.split(r'===\s*RECORD\s+(\d+)\s+RESULTS\s*===', response_text, flags=re.IGNORECASE)
        
        if len(record_sections) >= 3:
            for i in range(1, len(record_sections), 2):
                if i + 1 < len(record_sections):
                    record_number = record_sections[i]
                    record_content = record_sections[i + 1]
                    
                    # Remove closing separator
                    record_content = re.sub(r'={20,}.*?$', '', record_content, flags=re.MULTILINE).strip()
                    
                    record_data = self.parse_single_openai_record(record_content)
                    results.append(record_data)
        
        # Ensure we have the right number of results
        while len(results) < expected_records:
            results.append({k: "" for k in ["manufacturer", "item_id", "item_name", "website", "validation"]})
        
        return results[:expected_records]

    def parse_single_openai_record(self, content):
        """Parse a single OpenAI record's content"""
        record = {k: "" for k in ["manufacturer", "item_id", "item_name", "website", "validation"]}
        
        patterns = {
            "manufacturer": r"MANUFACTURER:\s*(.+)",
            "item_id": r"ITEM_ID:\s*(.+)",
            "item_name": r"ITEM_NAME:\s*(.+)",
            "website": r"WEBSITE:\s*(.+)",
            "validation": r"VALIDATION:\s*(.+)",
        }

        for field, pattern in patterns.items():
            match = re.search(pattern, content, re.I)
            if match:
                value = match.group(1).strip()
                if value.upper() not in ["NOT_FOUND", "NOT FOUND", "N/A", "NONE", "UNKNOWN"]:
                    record[field] = value
        
        return record

    def process_openai_batch(self, batch_records):
        """Process a batch of records through OpenAI"""
        if not batch_records:
            return []

        print(f"\n🤖 Processing OpenAI batch with {len(batch_records)} records")
        
        # Create batch prompt
        prompt = self.create_batch_query_for_manufacturing(batch_records)
        
        # Call OpenAI API
        result = self.call_openai_api(prompt)
        
        if result["success"]:
            # Parse response
            parsed_results = self.parse_openai_batch_response(result["content"], len(batch_records))
            
            print(f"   📈 OpenAI batch processing results:")
            successful_results = []
            failed_indices = []
            
            for i, (record_data, openai_result) in enumerate(zip(batch_records, parsed_results)):
                if any(openai_result.values()):  # If any field has data
                    # Update the dataframe with OpenAI results
                    index = record_data["index"]
                    
                    if openai_result["item_id"]:
                        self.df.at[index, 'Found Item Id using OpenAI'] = openai_result["item_id"]
                    if openai_result["website"]:
                        self.df.at[index, 'Search_URL_found using OpenAI'] = openai_result["website"]
                    
                    self.df.at[index, 'Verification_Step'] = "Step 4: OpenAI"
                    successful_results.append(record_data)
                    
                    print(f"   ✅ Record {i+1}: Found data via OpenAI")
                else:
                    failed_indices.append(i)
                    print(f"   ❌ Record {i+1}: No data found via OpenAI")
            
            # Return indices of failed records for Step 5 processing
            failed_records = [batch_records[i] for i in failed_indices]
            return failed_records
        else:
            print(f"   ❌ OpenAI API call failed: {result.get('error', 'Unknown error')}")
            return batch_records  # Return all records for Step 5 processing

    def add_to_openai_queue(self, index, row):
        """Add record to OpenAI processing queue with validation"""
        # Validate index before adding to queue
        if index >= len(self.df):
            print(f"⚠️ Warning: Skipping index {index} - out of bounds for dataframe length {len(self.df)}")
            return

        record_data = {
            "index": index,
            "Object Name": self.get_object_name(row),
            "Manufacturer Item Id": self.get_manufacturer_item_id(row),
            "Text": str(row.get("Text", "")).strip() if "Text" in row.index else "",
            "Proposed Manuf Name": self.get_proposed_manufacturer_name(row)
        }
        self.openai_queue.append(record_data)
        print(f"   📥 Added record {index + 1} to OpenAI queue (Queue size: {len(self.openai_queue)})")

    def process_openai_queue(self):
        """Process all records in OpenAI queue in batches with rate limiting"""
        if not self.openai_queue:
            return

        print(f"\n🤖 Processing OpenAI queue with {len(self.openai_queue)} records")
        print(f"📦 Batch size: {OPENAI_BATCH_SIZE}")
        print(f"⏱️ API delay: {API_CALL_DELAY_SECONDS} seconds between calls")
        
        while self.openai_queue:
            # Take a batch from the queue
            batch = self.openai_queue[:OPENAI_BATCH_SIZE]
            self.openai_queue = self.openai_queue[OPENAI_BATCH_SIZE:]
            
            print(f"\n📊 Processing OpenAI batch of {len(batch)} records...")
            
            # Process batch through OpenAI
            failed_records = self.process_openai_batch(batch)
            
            # Add failed records to Step 5 queue
            self.step5_queue.extend(failed_records)
            
            # Additional delay between batches if more to process
            if self.openai_queue:
                print(f"⏳ Brief pause between batches...")
                time.sleep(2)
        
        print(f"✅ OpenAI queue processing complete. {len(self.step5_queue)} records queued for Step 5")

    def process_step5_queue(self):
        """Process records that failed OpenAI processing through Google search"""
        if not self.step5_queue:
            return

        print(f"\n🔍 Processing Step 5 queue with {len(self.step5_queue)} records")

        for record_data in self.step5_queue:
            index = record_data["index"]
            print(f"\n📋 Step 5: Processing record {index + 1} (Google search)")

            # Add bounds checking
            if index >= len(self.df):
                print(f"⚠️ Warning: Index {index} out of bounds for dataframe length {len(self.df)}")
                print(f"❌ Record {index + 1}: Skipped due to index error")
                continue
            
            # Get row data safely
            try:
                row = self.df.iloc[index]
            except IndexError:
                print(f"❌ Record {index + 1}: Index {index} not accessible, skipping")
                continue

            manufacturer_name = self.get_manufacturer_name(row)
            manufacturer_item_id = self.get_manufacturer_item_id(row)
            object_name = self.get_object_name(row)

            search_result = None
            step5_found = False

            # Try different Google search combinations
            if object_name and manufacturer_name and not step5_found:
                search_query = f"{object_name} {manufacturer_name}"
                print(f"   Step 5a: Google search for: {search_query}")
                google_result = self.search_google_top_10_with_relevance(search_query, manufacturer_name)
                if google_result and google_result.get("found"):
                    search_result = google_result
                    step5_found = True
                    print(f"   ✅ Step 5a: Found via Google search")

            if not step5_found and manufacturer_item_id and manufacturer_name:
                search_query = f"{manufacturer_item_id} {manufacturer_name}"
                print(f"   Step 5b: Google search for: {search_query}")
                google_result = self.search_google_top_10_with_relevance(search_query, manufacturer_name)
                if google_result and google_result.get("found"):
                    search_result = google_result
                    step5_found = True
                    print(f"   ✅ Step 5b: Found via Google search")

            # Update results with bounds checking
            if search_result and search_result.get("found"):
                try:
                    self.df.at[index, 'Website_Verified'] = search_result.get("website", "")
                    self.df.at[index, 'Search_URL'] = search_result.get("url", "")
                    self.df.at[index, 'Verification_Step'] = "Step 5: Google Search"

                    extracted_id = self.extract_product_id_from_url(search_result.get("url", ""))
                    if extracted_id:
                        self.df.at[index, 'Google Manuf Item ID'] = extracted_id

                    print(f"   ✅ Record {index + 1}: Found via Google Step 5")
                except (IndexError, KeyError) as e:
                    print(f"   ❌ Record {index + 1}: Error updating dataframe: {e}")
            else:
                try:
                    self.df.at[index, 'Verification_Step'] = "Not found"
                    print(f"   ❌ Record {index + 1}: Not found in Step 5")
                except (IndexError, KeyError) as e:
                    print(f"   ❌ Record {index + 1}: Error updating dataframe: {e}")

        print(f"✅ Step 5 queue processing complete")

    # Keep all existing helper methods
    def get_manufacturer_item_id(self, row):
        for col in self.item_id_cols:
            if col in row.index:
                value = str(row[col]) if pd.notna(row[col]) else ""
                if value and value.lower() != 'nan' and value.strip():
                    return value.strip()
        return None

    def get_proposed_item_id(self, row):
        if self.proposed_item_col and self.proposed_item_col in row.index:
            value = str(row[self.proposed_item_col]) if pd.notna(row[self.proposed_item_col]) else ""
            if value and value.lower() != 'nan' and value.strip():
                return value.strip()
        return None

    def get_manufacturer_name(self, row):
        if self.manufacturer_col and self.manufacturer_col in row.index:
            manufacturer = str(row[self.manufacturer_col]) if pd.notna(row[self.manufacturer_col]) else ""
            return manufacturer.strip()
        return ""

    def get_object_name(self, row):
        if self.object_name_col and self.object_name_col in row.index:
            obj_name = str(row[self.object_name_col]) if pd.notna(row[self.object_name_col]) else ""
            return obj_name.strip()
        return ""

    def get_proposed_manufacturer_name(self, row):
        if (self.proposed_manuf_name_col and 
            isinstance(self.proposed_manuf_name_col, str) and 
            self.proposed_manuf_name_col in row.index):
            proposed_manuf = str(row[self.proposed_manuf_name_col]) if pd.notna(row[self.proposed_manuf_name_col]) else ""
            return proposed_manuf.strip()
        return ""

    def extract_keywords_from_object_name(self, object_name):
        if not object_name:
            return []
        keywords = re.findall(r'#([^\s#]+)', object_name)
        cleaned_keywords = []
        for keyword in keywords:
            cleaned = re.sub(r'[^\w\-]', '', keyword)
            if cleaned and len(cleaned) > 2:
                cleaned_keywords.append(cleaned)
        return cleaned_keywords        

    def extract_product_id_from_url(self, url):
        if not url:
            return ""
        
        # Handle query parameters first (common in manufacturer websites)
        try:
            from urllib.parse import urlparse, parse_qs
            parsed_url = urlparse(url)
            # Check common parameter names for product IDs
            query_params = parse_qs(parsed_url.query)
            for param_name in ['partNumber', 'partnumber', 'part_number', 'productId', 'product_id', 'itemId', 'item_id', 'model', 'sku']:
                if param_name in query_params and query_params[param_name]:
                    product_id = query_params[param_name][0].strip()
                    if product_id:
                        return product_id
        except:
            pass
        
        # Original patterns for e-commerce sites
        patterns = [
            r'/dp/([A-Z0-9]{8,15})',  # Amazon
            r'/p/itm([A-Z0-9]{8,})',  # eBay variant
            r'/itm/(?:[^/]+)/(\d{9,15})',  # eBay
            r'/product/([A-Z0-9\-]{6,25})',  # Generic product
            r'/part/([A-Z0-9\-]{6,25})',  # Parts
            r'/item/([A-Z0-9\-]{6,25})',  # Items
            r'/detail/([A-Z0-9\-]{6,25})',  # Details
        ]
        
        for pattern in patterns:
            match = re.search(pattern, url, re.IGNORECASE)
            if match:
                return match.group(1)
        
        # Fallback: extract from path segments
        path_parts = [part for part in url.split('/') if part and len(part) > 3]
        for part in reversed(path_parts):  # Start from end
            if part.lower() not in {'product','products','item','itm','dp','detail','webcatalog','s3s','en-jp'}:
                # Check if it looks like a product ID (contains letters/numbers/hyphens)
                if re.match(r'^[A-Z0-9\-]{4,25}$', part, re.IGNORECASE):
                    return part
        
        return ""

    def search_manufacturer_website(self, manufacturer_name, search_term):
        if manufacturer_name.upper() not in self.manufacturer_websites:
            logging.warning(f"No website configured for manufacturer: {manufacturer_name}")
            return None

        website_url = self.manufacturer_websites[manufacturer_name.upper()]

        try:
            logging.info(f"Searching {manufacturer_name} website for: {search_term}")
            self.driver.get(website_url)
            time.sleep(4)

            search_selectors = [
                "input[name='search']",
                "input[type='search']", 
                "input[placeholder*='search' i]",
                "input[placeholder*='Search' i]",
                "input[placeholder*='part' i]",
                "input[placeholder*='product' i]",
                "#search-box",
                "#search",
                ".search-input",
                ".search-field",
                "[aria-label*='search' i]",
                "[id*='search' i]",
                "[class*='search' i] input",
                "input[class*='search' i]"
            ]

            search_box = None
            for selector in search_selectors:
                try:
                    element = WebDriverWait(self.driver, 6).until(
                        EC.element_to_be_clickable((By.CSS_SELECTOR, selector))
                    )

                    if element.is_enabled() and element.is_displayed():
                        self.driver.execute_script("arguments[0].scrollIntoView(true);", element)
                        time.sleep(1)
                        self.driver.execute_script("arguments[0].focus();", element)
                        time.sleep(0.5)
                        search_box = element
                        logging.info(f"Found and prepared search box using: {selector}")
                        break
                except Exception as e:
                    logging.debug(f"Selector {selector} failed: {e}")
                    continue

            if not search_box:
                logging.warning(f"No interactable search box found on {manufacturer_name} website")
                return None

            try:
                self.driver.execute_script("arguments[0].value = '';", search_box)
                time.sleep(0.5)

                try:
                    search_box.clear()
                    search_box.send_keys(search_term)
                except:
                    self.driver.execute_script(f"arguments[0].value = '{search_term}';", search_box)

                time.sleep(1)

                try:
                    search_box.send_keys(Keys.RETURN)
                except:
                    try:
                        search_btn = self.driver.find_element(By.CSS_SELECTOR, "button[type='submit'], .search-button, .search-btn")
                        search_btn.click()
                    except:
                        self.driver.execute_script("arguments[0].dispatchEvent(new KeyboardEvent('keydown', {key: 'Enter'}));", search_box)

                time.sleep(5)

            except Exception as e:
                logging.warning(f"Error performing search interaction: {e}")

            current_url = self.driver.current_url
            page_source = self.driver.page_source.lower()

            if search_term.lower() in page_source:
                product_title = self.extract_product_title(search_term)
                return {
                    "found": True,
                    "title": product_title or f"{search_term} found on {manufacturer_name}",
                    "url": current_url,
                    "website": f"{manufacturer_name} Official Website",
                    "search_term": search_term
                }

            return None

        except Exception as e:
            logging.error(f"Error searching {manufacturer_name} website: {e}")
            return None
    
    def extract_product_title(self, search_term):
        title_selectors = [
            f"h1:contains('{search_term}')",
            f"h2:contains('{search_term}')",
            f"h3:contains('{search_term}')",
            ".product-title",
            ".product-name",
            ".result-title",
            "h1", "h2", "h3"
        ]
        
        for selector in title_selectors:
            try:
                if ':contains' in selector:
                    xpath = f"//*[contains(translate(text(), 'ABCDEFGHIJKLMNOPQRSTUVWXYZ', 'abcdefghijklmnopqrstuvwxyz'), '{search_term.lower()}')]"
                    elements = self.driver.find_elements(By.XPATH, xpath)
                    if elements:
                        return elements[0].text.strip()
                else:
                    elements = self.driver.find_elements(By.CSS_SELECTOR, selector)
                    for element in elements:
                        text = element.text.strip()
                        if search_term.lower() in text.lower():
                            return text
            except:
                continue
        
        try:
            page_title = self.driver.title
            if search_term.lower() in page_title.lower():
                return page_title
        except:
            pass
        
        return None

    def search_google_top_10_with_relevance(self, query, manufacturer_name):
        try:
            search_query = query
            logging.info(f"Google top 10 relevance search for: {search_query}")
            
            encoded_query = urllib.parse.quote_plus(search_query)
            google_url = f"https://www.google.com/search?q={encoded_query}&num=10"
            self.driver.get(google_url)
            time.sleep(5)
            
            results = []
            container_selectors = [".tF2Cxc", ".g", "[data-ved]"]
            
            for selector in container_selectors:
                try:
                    containers = self.driver.find_elements(By.CSS_SELECTOR, selector)
                    if containers:
                        for i, container in enumerate(containers[:10]):  # Top 10 results
                            try:
                                title_elem = container.find_element(By.CSS_SELECTOR, "h3")
                                title = title_elem.text.strip()
                                link_elem = container.find_element(By.CSS_SELECTOR, "a")
                                url = link_elem.get_attribute("href")
                                
                                if url and "google.com" not in url:
                                    domain = self.extract_domain_name(url)
                                    product_id = self.extract_product_id_from_url(url)
                                    if not product_id:
                                        product_id = self.extract_product_id_from_title(title, query)
                                    
                                    relevance_score = self.calculate_relevance_score(
                                        title, url, query, manufacturer_name, i
                                    )
                                    
                                    results.append({
                                        "title": title,
                                        "url": url,
                                        "website": domain,
                                        "product_id": product_id,
                                        "relevance_score": relevance_score,
                                        "position": i + 1
                                    })
                            except:
                                continue
                        break
                except:
                    continue
            
            results.sort(key=lambda x: x["relevance_score"], reverse=True)
            
            if results:
                best_result = results[0]
                print(f"   Selected result with relevance score: {best_result['relevance_score']:.2f}")
                print(f"   Title: {best_result['title'][:100]}...")
                print(f"   URL: {best_result['url']}")
                
                return {
                    "found": True,
                    "title": best_result["title"],
                    "url": best_result["url"],
                    "website": best_result["website"],
                    "search_term": query,
                    "product_id": best_result["product_id"],
                    "relevance_score": best_result["relevance_score"]
                }
            
            return None
            
        except Exception as e:
            logging.error(f"Google top 10 relevance search error: {e}")
            return None

    def calculate_relevance_score(self, title, url, query, manufacturer_name, position):
        """Calculate relevance score for search results"""
        score = 0.0
        title_lower = title.lower()
        url_lower = url.lower()
        query_lower = query.lower()
        
        # Position score (higher position = lower score)
        position_score = max(0, (10 - position) / 10 * 20)  # Max 20 points
        score += position_score
        
        # Exact query match in title (high weight)
        if query_lower in title_lower:
            score += 30
        
        # Exact query match in URL
        if query_lower in url_lower:
            score += 25
        
        # Manufacturer name match
        if manufacturer_name and manufacturer_name.lower() in title_lower:
            score += 20
        
        if manufacturer_name and manufacturer_name.lower() in url_lower:
            score += 15
        
        # Partial query matches
        query_words = query_lower.split()
        title_words = title_lower.split()
        url_words = url_lower.replace('/', ' ').replace('-', ' ').split()
        
        # Count matching words
        title_matches = sum(1 for word in query_words if word in title_words)
        url_matches = sum(1 for word in query_words if word in url_words)
        
        # Word match scoring
        if len(query_words) > 0:
            title_match_ratio = title_matches / len(query_words)
            url_match_ratio = url_matches / len(query_words)
            score += title_match_ratio * 15  # Max 15 points
            score += url_match_ratio * 10    # Max 10 points
        
        # Domain relevance (manufacturer websites get bonus)
        domain = self.extract_domain_name(url).lower()
        if manufacturer_name and manufacturer_name.lower() in domain:
            score += 25
        
        # Official/manufacturer website indicators
        official_indicators = ['official', 'manufacturer', 'datasheet', 'specifications', 'product']
        for indicator in official_indicators:
            if indicator in title_lower or indicator in url_lower:
                score += 5
        
        return min(score, 100.0)  # Cap at 100

    def extract_product_id_from_title(self, title, query):
        """Extract product ID from title text using various patterns"""
        if not title:
            return ""
        
        # Look for the original query term in title (exact match)
        if query and query.upper() in title.upper():
            return query
        
        # Common manufacturer part number patterns
        patterns = [
            r'\b([A-Z]{2,6}\d{2,6}[-_][A-Z0-9]{2,6})\b',  # KQ2L11-U03 pattern
            r'\b([A-Z]{2,4}\d{1,4}[A-Z]{1,4}\d{1,4}[-_][A-Z0-9]{1,6})\b',  # Extended pattern
            r'\b([A-Z]\d{4,6}[A-Z]?)\b',  # Simple alphanumeric
            r'\b([A-Z]{2,4}[-_]\d{2,6}[-_]?[A-Z0-9]*)\b',  # Dash separated
            r'\b([A-Z0-9]{6,15})\b',  # Generic alphanumeric 6-15 chars
        ]
        
        for pattern in patterns:
            matches = re.findall(pattern, title.upper())
            if matches:
                return matches[0]
        
        return ""

    def is_relevant_result(self, title, url, query, manufacturer_name):
        """Check if the search result is relevant to the query"""
        title_lower = title.lower()
        url_lower = url.lower()
        query_lower = query.lower()
        
        if query_lower in title_lower or query_lower in url_lower:
            return True
        
        if manufacturer_name and manufacturer_name.lower() in title_lower:
            return True
        
        if len(query) >= 4:
            query_parts = re.findall(r'[A-Z0-9]+', query.upper())
            title_parts = re.findall(r'[A-Z0-9]+', title.upper())
            
            matches = sum(1 for part in query_parts if part in ' '.join(title_parts))
            if matches >= len(query_parts) * 0.5:
                return True
        
        return False

    def extract_domain_name(self, url):
        try:
            domain = url.replace("https://", "").replace("http://", "").replace("www.", "")
            domain = domain.split("/")[0]
            return domain.upper() if domain else "Unknown"
        except:
            return "Unknown"
    
    def save_after_each_record(self):
        """Save results after each record processing"""
        if self.output_file_path:
            try:
                self.df.to_excel(self.output_file_path, index=False)
                logging.info(f"Progress saved after record processing")
            except Exception as e:
                logging.error(f"Error saving progress: {e}")

    def process_records(self, validator_name="Sagar"):
        if self.df is None or len(self.df) == 0:
            logging.error("No data to process")
            return
        
        print(f"\n📊 DATAFRAME DEBUG INFO:")
        print(f"   Length: {len(self.df)}")
        print(f"   Index range: {self.df.index.min()} to {self.df.index.max()}")
        print(f"   Index type: {type(self.df.index)}")
        print(f"   Sample indices: {list(self.df.index[:5])}")
        
        # Initialize queues
        self.openai_queue = []
        self.step5_queue = []
        
        self.setup_driver()
        try:
            for index, row in self.df.iterrows():
                logging.info(f"Processing record {index + 1}/{len(self.df)}")
                
                manufacturer_name = self.get_manufacturer_name(row)
                manufacturer_item_id = self.get_manufacturer_item_id(row)
                proposed_item_id = self.get_proposed_item_id(row)
                object_name = self.get_object_name(row)
                proposed_manufacturer_name = self.get_proposed_manufacturer_name(row)
                
                print(f"\n🔍 Processing Record {index + 1}:")
                print(f"   Manufacturer: {manufacturer_name}")
                print(f"   Manufacturer Item ID: {manufacturer_item_id}")
                print(f"   Proposed Item ID: {proposed_item_id}")
                print(f"   Object Name: {object_name}")
                
                search_result = None
                verification_step = ""
                step2_failed = False
                found_item_id_using_text = ""
                
                # Always set Validated column for all processed records
                if self.validated_col:
                    self.df.at[index, self.validated_col] = validator_name
                
                self.df.at[index, 'Manufacturer Item Id Verified'] = "NO"
                self.df.at[index, 'Proposed Manuf Item Id Verified'] = "NO"
                self.df.at[index, 'Found Item Id using Text'] = ""
                self.df.at[index, 'Found Item Id using OpenAI'] = ""
                self.df.at[index, 'Search_URL_found using OpenAI'] = ""
                
                # Step 1: Manufacturer Item ID
                if manufacturer_item_id and manufacturer_name:
                    print(f"📋 Step 1: Searching for Manufacturer Item ID: {manufacturer_item_id}")
                    search_result = self.search_manufacturer_website(manufacturer_name, manufacturer_item_id)
                    if search_result:
                        self.df.at[index, 'Manufacturer Item Id Verified'] = "YES"
                        verification_step = "Step 1: Manufacturer Item ID"
                        print(f"✅ Step 1: Found {manufacturer_item_id} on {manufacturer_name} website")
                
                # Step 2: Proposed Item ID
                if not search_result and proposed_item_id and proposed_item_id != manufacturer_item_id:
                    print(f"📋 Step 2: Searching for Proposed Item ID: {proposed_item_id}")
                    manuf_for_proposed_search = proposed_manufacturer_name if proposed_manufacturer_name else manufacturer_name
                    if manuf_for_proposed_search:
                        search_result = self.search_manufacturer_website(manuf_for_proposed_search, proposed_item_id)
                    
                    if search_result:
                        self.df.at[index, 'Proposed Manuf Item Id Verified'] = "YES"
                        verification_step = "Step 2: Proposed Item ID"
                        print(f"✅ Step 2: Found {proposed_item_id} on {manuf_for_proposed_search} website")
                    else:
                        step2_failed = True
                        print(f"❌ Step 2: Failed to find {proposed_item_id}")
                
                # Step 3: Manufacturer Site Text Search (only if Step 2 failed)
                if not search_result and step2_failed and manufacturer_name:
                    print(f"📋 Step 3: Manufacturer Site Text Search (Step 2 failed)")
                    
                    # First: manufacturer_item_id + text
                    if manufacturer_item_id:
                        search_term = f"{manufacturer_item_id} specifications datasheet"
                        print(f"   Step 3a: Searching for: {search_term}")
                        step3_result = self.search_manufacturer_website(manufacturer_name, search_term)
                        if step3_result:
                            search_result = step3_result
                            verification_step = "Step 3: Manufacturer Item ID + Text"
                            found_item_id_using_text = manufacturer_item_id
                            print(f"✅ Step 3a: Found with specifications text")
                    
                    # Second: Object Name + text
                    if not search_result and object_name:
                        search_term = f"{object_name} specifications datasheet"
                        print(f"   Step 3b: Searching for: {search_term}")
                        step3_result = self.search_manufacturer_website(manufacturer_name, search_term)
                        if step3_result:
                            search_result = step3_result
                            verification_step = "Step 3: Object Name + Text"
                            found_item_id_using_text = object_name
                            print(f"✅ Step 3b: Found with object name + text")
                    
                    # Third: Object Name + Manufacturer Item ID + text
                    if not search_result and object_name and manufacturer_item_id:
                        search_term = f"{object_name} {manufacturer_item_id} specifications datasheet"
                        print(f"   Step 3c: Searching for: {search_term}")
                        step3_result = self.search_manufacturer_website(manufacturer_name, search_term)
                        if step3_result:
                            search_result = step3_result
                            verification_step = "Step 3: Object Name + Item ID + Text"
                            found_item_id_using_text = f"{object_name} {manufacturer_item_id}"
                            print(f"✅ Step 3c: Found with combined search + text")
                
                # Step 4: OpenAI Batch Processing (Queue records that failed Steps 1-3)
                if not search_result:
                    print(f"📋 Step 4: Adding to OpenAI queue for batch processing")
                    self.add_to_openai_queue(index, row)
                
                # Update results for successful steps 1-3
                if search_result and search_result.get("found"):
                    if not self.df.at[index, 'Website_Verified']:
                        self.df.at[index, 'Website_Verified'] = search_result.get("website", "")
                    if not self.df.at[index, 'Search_URL']:
                        self.df.at[index, 'Search_URL'] = search_result.get("url", "")
                    
                    # Extract product ID if available
                    extracted_id = self.extract_product_id_from_url(search_result.get("url", ""))
                    if extracted_id:
                        self.df.at[index, 'Google Manuf Item ID'] = extracted_id
                    elif search_result.get("product_id"):
                        self.df.at[index, 'Google Manuf Item ID'] = search_result.get("product_id", "")
                    
                    self.df.at[index, 'Verification_Step'] = verification_step
                    print(f"✅ Record {index + 1}: Verified successfully in Steps 1-3")
                
                # Store found item id using text
                self.df.at[index, 'Found Item Id using Text'] = found_item_id_using_text
                
                # Save after each record
                self.save_after_each_record()
                print(f"💾 Progress saved after record {index + 1}")
                
                time.sleep(1)

            # Process OpenAI queue in batches
            print(f"\n🤖 STEP 4: PROCESSING OPENAI QUEUE")
            self.process_openai_queue()
            
            # Save after OpenAI processing
            self.save_after_each_record()
            print(f"💾 Progress saved after OpenAI processing")
            
            # Process Step 5 queue (records that failed OpenAI)
            print(f"\n🔍 STEP 5: PROCESSING GOOGLE SEARCH QUEUE")
            self.process_step5_queue()
            
            # Final save
            self.save_after_each_record()
            print(f"💾 Final progress saved")

        except KeyboardInterrupt:
            print("\n⚠️  KeyboardInterrupt detected (Ctrl+C pressed)")
            print("🛑 Stopping process and saving all processed data...")
            
            # Process any remaining queued records before stopping
            if self.openai_queue:
                print("🤖 Processing remaining OpenAI queue...")
                self.process_openai_queue()
            
            if self.step5_queue:
                print("🔍 Processing remaining Step 5 queue...")
                self.process_step5_queue()
            
            self.save_results()
            print("✅ Data saved successfully. Process stopped by user.")
            return
            
        except Exception as e:
            logging.error(f"Error in processing: {e}")
            import traceback
            traceback.print_exc()
            print("🛑 Unexpected error occurred. Saving processed data...")
            self.save_results()
            
        finally:
            if self.driver:
                self.driver.quit()
                print("🔚 Browser driver closed.")

    def save_results(self, output_file_path=None):
        if output_file_path is None:
            if self.output_file_path:
                output_file_path = self.output_file_path
            else:
                output_file_path = self.excel_file_path.replace('.xlsx', '_multi_manufacturer_verified.xlsx')

        try:
            self.df.to_excel(output_file_path, index=False)
            logging.info(f"Results saved to {output_file_path}")
            
            total_records = len(self.df)
            processed_records = len(self.df[self.df['Verification_Step'].notna() & (self.df['Verification_Step'] != '')])
            verified_records = len(self.df[self.df['Website_Verified'].notna() & (self.df['Website_Verified'] != '')])
            openai_records = len(self.df[self.df['Found Item Id using OpenAI'].notna() & (self.df['Found Item Id using OpenAI'] != '')])

            print("\n= VERIFICATION SUMMARY =")
            print(f"📊 Total records: {total_records}")
            print(f"🔄 Records processed: {processed_records}")
            print(f"✅ Successfully verified: {verified_records}")
            print(f"🤖 Found via OpenAI: {openai_records}")
            print(f"❌ Not verified: {processed_records - verified_records}")
            if processed_records > 0:
                print(f"📈 Success rate: {(verified_records/processed_records)*100:.1f}%")
            print(f"💾 Results saved to: {output_file_path}")

            if 'Verification_Step' in self.df.columns:
                step_counts = self.df[self.df['Verification_Step'].notna()]['Verification_Step'].value_counts()
                print("\n= VERIFICATION STEP BREAKDOWN =")
                for step, count in step_counts.items():
                    if step and step != 'Not found':
                        print(f"📋 {step}: {count} records")
                not_found = step_counts.get('Not found', 0)
                if not_found > 0:
                    print(f"❌ Not found: {not_found} records")

        except Exception as e:
            logging.error(f"Error saving results: {e}")

    # NEW: Multi-manufacturer processing methods
    def process_multiple_manufacturers(self, manufacturers_array, record_limit_per_manufacturer=None, validator_name="Sagar"):
        """Process multiple manufacturers sequentially"""
        print(f"\n🏭 MULTI-MANUFACTURER PROCESSING INITIATED")
        print(f"📋 Manufacturers to process: {manufacturers_array}")
        print(f"📊 Max records per manufacturer: {record_limit_per_manufacturer or 'ALL'}")
        print(f"⚡ API delay: {API_CALL_DELAY_SECONDS} seconds between OpenAI calls")
        print(f"📦 OpenAI batch size: {OPENAI_BATCH_SIZE}")
        
        # Initialize overall tracking
        self.overall_stats = {
            'total_manufacturers': len(manufacturers_array),
            'completed_manufacturers': 0,
            'total_records_processed': 0,
            'total_successful_verifications': 0,
            'start_time': time.time(),
            'manufacturer_results': []
        }
        
        # Load master dataframe once
        master_df = pd.read_excel(self.excel_file_path)
        print(f"✅ Loaded {len(master_df):,} total records from Excel")
        
        # Detect manufacturer column from master dataframe
        for col in master_df.columns:
            col_clean = str(col).replace('\n', ' ').strip().lower()
            if 'manufacturer' in col_clean and 'name' in col_clean:
                self.manufacturer_col = col
                break
        
        # Process each manufacturer
        for idx, manufacturer in enumerate(manufacturers_array, 1):
            print(f"\n" + "="*80)
            print(f"🏭 PROCESSING MANUFACTURER {idx}/{len(manufacturers_array)}: {manufacturer}")
            print(f"="*80)
            
            # Get dynamic record count for this manufacturer
            total_records_for_manuf = self.get_manufacturer_record_count(master_df, manufacturer)
            
            if total_records_for_manuf == 0:
                print(f"⚠️ No records found for manufacturer: {manufacturer}")
                self.overall_stats['manufacturer_results'].append({
                    'manufacturer': manufacturer,
                    'total_records': 0,
                    'processed_records': 0,
                    'successful_verifications': 0,
                    'processing_time': 0,
                    'output_file': None,
                    'status': 'NO_DATA'
                })
                continue
            
            print(f"📊 Found {total_records_for_manuf:,} records for {manufacturer}")
            
            # Apply record limit if specified
            records_to_process = total_records_for_manuf
            if record_limit_per_manufacturer and record_limit_per_manufacturer < total_records_for_manuf:
                records_to_process = record_limit_per_manufacturer
                print(f"🔒 Limited to {records_to_process:,} records per manufacturer setting")
            
            # Process this manufacturer
            try:
                manufacturer_start_time = time.time()
                
                # Generate output filename for this manufacturer
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                output_file = f"{manufacturer}_{timestamp}_verified.xlsx"
                self.output_file_path = output_file
                
                # Load and filter data for this specific manufacturer
                success = self.load_and_filter_data(
                    record_limit=records_to_process, 
                    allowed_manufacturers=[manufacturer]
                )
                
                if success and len(self.df) > 0:
                    print(f"🎯 Processing {len(self.df):,} records for {manufacturer}")
                    
                    # Process records for this manufacturer
                    self.process_records(validator_name=validator_name)
                    
                    manufacturer_processing_time = time.time() - manufacturer_start_time
                    
                    # Calculate success metrics
                    total_processed = len(self.df)
                    verified_records = len(self.df[self.df['Website_Verified'].notna() & (self.df['Website_Verified'] != '')])
                    success_rate = (verified_records / total_processed * 100) if total_processed > 0 else 0
                    
                    # Update overall statistics
                    self.overall_stats['completed_manufacturers'] += 1
                    self.overall_stats['total_records_processed'] += total_processed
                    self.overall_stats['total_successful_verifications'] += verified_records
                    
                    # Store manufacturer-specific results
                    self.overall_stats['manufacturer_results'].append({
                        'manufacturer': manufacturer,
                        'total_records': total_records_for_manuf,
                        'processed_records': total_processed,
                        'successful_verifications': verified_records,
                        'success_rate': success_rate,
                        'processing_time': manufacturer_processing_time,
                        'output_file': output_file,
                        'status': 'COMPLETED'
                    })
                    
                    # Save final results for this manufacturer
                    self.save_results(output_file)
                    
                    print(f"✅ {manufacturer} processing completed successfully!")
                    print(f"📄 Output file: {output_file}")
                    print(f"📊 Processed: {total_processed:,} records")
                    print(f"✅ Verified: {verified_records:,} records")
                    print(f"📈 Success rate: {success_rate:.1f}%")
                    print(f"⏱️ Time: {manufacturer_processing_time/60:.1f} minutes")
                    
                else:
                    print(f"❌ No data loaded for {manufacturer}")
                    self.overall_stats['manufacturer_results'].append({
                        'manufacturer': manufacturer,
                        'total_records': total_records_for_manuf,
                        'processed_records': 0,
                        'successful_verifications': 0,
                        'processing_time': 0,
                        'output_file': None,
                        'status': 'NO_DATA'
                    })
                
                # Progress update
                progress = (idx / len(manufacturers_array)) * 100
                elapsed_time = time.time() - self.overall_stats['start_time']
                print(f"📈 Overall progress: {progress:.1f}% ({idx}/{len(manufacturers_array)} manufacturers)")
                print(f"⏱️ Total elapsed time: {elapsed_time/60:.1f} minutes")
                
                # Brief pause between manufacturers
                if idx < len(manufacturers_array):
                    print("⏳ Brief pause before next manufacturer...")
                    time.sleep(5)
                    
            except Exception as e:
                print(f"❌ Error processing {manufacturer}: {e}")
                logging.error(f"Error processing manufacturer {manufacturer}: {e}")
                self.overall_stats['manufacturer_results'].append({
                    'manufacturer': manufacturer,
                    'total_records': total_records_for_manuf,
                    'processed_records': 0,
                    'successful_verifications': 0,
                    'processing_time': 0,
                    'output_file': None,
                    'status': 'ERROR',
                    'error': str(e)
                })
        
        # Final summary
        self.print_final_summary()
        return self.overall_stats

    def print_final_summary(self):
        """Print comprehensive final summary"""
        total_time = time.time() - self.overall_stats['start_time']
        
        print(f"\n" + "="*100)
        print(f"🎉 MULTI-MANUFACTURER PROCESSING COMPLETED!")
        print(f"="*100)
        
        print(f"📊 OVERALL STATISTICS:")
        print(f"   🏭 Total manufacturers: {self.overall_stats['total_manufacturers']}")
        print(f"   ✅ Successfully completed: {self.overall_stats['completed_manufacturers']}")
        print(f"   📋 Total records processed: {self.overall_stats['total_records_processed']:,}")
        print(f"   🎯 Total successful verifications: {self.overall_stats['total_successful_verifications']:,}")
        
        if self.overall_stats['total_records_processed'] > 0:
            overall_success_rate = (self.overall_stats['total_successful_verifications'] / 
                                  self.overall_stats['total_records_processed']) * 100
            print(f"   📈 Overall success rate: {overall_success_rate:.1f}%")
        
        print(f"   ⏱️ Total processing time: {total_time/60:.1f} minutes")
        print(f"   ⚡ API delay setting: {API_CALL_DELAY_SECONDS} seconds")
        print(f"   📦 OpenAI batch size: {OPENAI_BATCH_SIZE}")
        
        print(f"\n📋 MANUFACTURER-BY-MANUFACTURER RESULTS:")
        print(f"{'Manufacturer':<20} {'Status':<10} {'Records':<8} {'Verified':<8} {'Rate':<6} {'Time':<8} {'Output File'}")
        print("-" * 100)
        
        for result in self.overall_stats['manufacturer_results']:
            status = result['status']
            records = f"{result['processed_records']:,}"
            verified = f"{result['successful_verifications']:,}"
            rate = f"{result.get('success_rate', 0):.1f}%" if result['processed_records'] > 0 else "N/A"
            time_str = f"{result['processing_time']/60:.1f}m"
            output = result.get('output_file', 'N/A')[:25] + "..." if result.get('output_file') and len(result.get('output_file', '')) > 25 else result.get('output_file', 'N/A')
            
            print(f"{result['manufacturer']:<20} {status:<10} {records:<8} {verified:<8} {rate:<6} {time_str:<8} {output}")
        
        print(f"\n🎯 All output files are saved in the current directory")
        print(f"📝 Check the log for detailed processing information")
        print("="*100)

def main():
    EXCEL_FILE_PATH = "COTs Data Cleanup - 2025 R1.xlsx"
    
    print("🚀 Starting Multi-Manufacturer Verification Process with OpenAI Integration...")
    print("📋 5-Step Verification Process:")
    print("   Step 1: Check Manufacturer Item ID on official websites")
    print("   Step 2: Check Proposed Item ID if different")
    print("   Step 3: Manufacturer site text search with specifications/datasheet")
    print("   Step 4: OpenAI batch processing for failed records")
    print("   Step 5: Google top-10 search with relevance scoring for OpenAI failures")
    print("   🔄 Auto-save: Progress saved after each step")
    print("   ⚡ Interrupt: Press Ctrl+C to stop and save all processed data")
    print(f"   🤖 OpenAI batch size: {OPENAI_BATCH_SIZE}")
    print(f"   ⏱️ API delay: {API_CALL_DELAY_SECONDS} seconds between OpenAI calls")

    verifier = MultiManufacturerVerifier(EXCEL_FILE_PATH)

    # 🔧 CONFIGURATION
    manufacturers_array = MANUFACTURERS_ARRAY
    record_limit_per_manufacturer = None  # Set to None for all records
    validator_name = "Sagar"

    print(f"\n📋 Configuration:")
    print(f"   Manufacturers: {len(manufacturers_array)} total")
    print(f"   Manufacturers list: {manufacturers_array}")
    print(f"   Record Limit per Manufacturer: {record_limit_per_manufacturer or 'ALL'}")
    print(f"   Validator Name: {validator_name}")
    print(f"   OpenAI Batch Size: {OPENAI_BATCH_SIZE}")
    print(f"   API Call Delay: {API_CALL_DELAY_SECONDS} seconds")

    # Confirm before starting
    if input(f"\n🚀 Start multi-manufacturer processing for {len(manufacturers_array)} manufacturers? (y/N): ").lower() != "y":
        print("❌ Processing cancelled by user")
        return

    # Process all manufacturers
    final_results = verifier.process_multiple_manufacturers(
        manufacturers_array=manufacturers_array,
        record_limit_per_manufacturer=record_limit_per_manufacturer,
        validator_name=validator_name
    )
    
    if final_results:
        print(f"\n🎉 Multi-manufacturer processing completed!")
        print(f"📊 Check the summary above for detailed results")
    else:
        print("❌ Multi-manufacturer processing failed")

if __name__ == "__main__":
    main()
