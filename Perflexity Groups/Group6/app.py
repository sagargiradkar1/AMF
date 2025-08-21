import os, re, time, logging, requests
from datetime import datetime
from typing import Dict, Tuple, Optional, List
from dotenv import load_dotenv
import pandas as pd
import threading

# ────────────────────────── GLOBAL CONFIGURATION ─────────────────────────

# 🔧 BATCH PROCESSING & RATE LIMITING CONFIGURATION
BATCH_SIZE = 1  # Perplexity API batch size (multiple records per API call)
CHUNK_SIZE = 1  # Records per chunk
API_CALL_DELAY_SECONDS = 5  # Delay between API calls (adjustable)
RATE_LIMIT_BACKOFF_SECONDS = 60  # Wait time when rate limited
MAX_WORKERS = 1  # Sequential processing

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

# ────────────────────────── LOGGING (UTF-8 SAFE) ─────────────────────────

class UTF8StreamHandler(logging.StreamHandler):
    def emit(self, record):
        try:
            super().emit(record)
        except UnicodeEncodeError:
            record.msg = str(record.msg).encode("ascii", "replace").decode("ascii")
            super().emit(record)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("manufacturer_enrichment.log", encoding="utf-8"),
        UTF8StreamHandler(),
    ],
)

logger = logging.getLogger(__name__)

# ───────────────────────────── ENHANCED BATCH PROCESSING ENRICHER ────────────────────────────────

class BatchManufacturerEnricher:
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.base_url = "https://api.perplexity.ai/chat/completions"
        self.session = requests.Session()
        self.total_api_calls = 0
        self.successful_calls = 0
        self.batch_calls = 0
        
        # Batch processing queues
        self.processing_queue = []
        self.retry_queue = []  # For records that failed API processing
        
        # Sequential processing control
        self.current_batch = 0
        self.batch_lock = threading.Condition()
        self.master_df = pd.DataFrame()
        
        # Multi-manufacturer tracking
        self.overall_stats = {
            'total_manufacturers': 0,
            'completed_manufacturers': 0,
            'total_records_processed': 0,
            'total_successful_enrichments': 0,
            'start_time': None,
            'manufacturer_results': []
        }
        
        # Manufacturer-specific website preferences
        self.manufacturer_websites = {
            "SMC": ["smcworld.com", "smcpneumatics.com", "smc.com"],
            "WEIDMULLER": ["weidmuller.com"],
            "SIEMENS": ["siemens.com"],
            "FESTO": ["festo.com", "festo.de"],
            "IGUS": ["igus.com", "igus.de"],
            "PARKER": ["parker.com"],
            "BOSCH": ["bosch.com", "boschrexroth.com"],
            "ABB": ["abb.com"],
            "SCHNEIDER": ["schneider-electric.com"],
            "HAMMOND": ["hammondmfg.com"],
            "PANDUIT": ["panduit.com"],
            "SOLBERG": ["solbergmfg.com"],
            "MELTRIC": ["meltric.com"]
        }

    def get_manufacturer_record_count(self, df, manufacturer):
        """Dynamically calculate record count for a specific manufacturer"""
        manuf_column = self.find_manufacturer_column(df)
        if manuf_column:
            mask = (
                df[manuf_column]
                .astype(str)
                .str.replace(r"\s+", " ", regex=True)
                .str.strip()
                .str.upper()
                .str.contains(manufacturer.upper(), na=False)
            )
            return len(df[mask])
        return 0

    def find_manufacturer_column(self, df):
        """Find manufacturer column in dataframe"""
        for col in df.columns:
            col_clean = str(col).replace("\n", " ").lower()
            if "manufacturer" in col_clean and "name" in col_clean:
                return col
        return None

    # ──────────── BATCH PROCESSING METHODS ────────────

    def create_batch_query(self, rows: List[dict]) -> Tuple[str, str]:
        """Create a batch query for multiple records - MAIN METHOD FOR BATCH PROCESSING"""
        
        print(f"🔄 Creating batch prompt for {len(rows)} records")
        
        batch_context = []
        for i, row in enumerate(rows, 1):
            obj = str(row.get("Object Name", "")).strip()
            manuf = str(row.get("Proposed Manuf Name", "") or
                       row.get("Proposed\nManuf Name", "")).strip()
            part = str(row.get("Proposed Manuf Item Id", "") or
                      row.get("Proposed\nManuf Item Id", "")).strip()
            desc = str(row.get("Text", "")).strip()
            cat = str(row.get("Classification", "")).strip()

            print(f"   📝 Record {i}: {part} ({manuf})")

            # Get preferred websites for this manufacturer
            preferred_sites = ""
            if manuf and manuf.upper() in self.manufacturer_websites:
                sites = ", ".join(self.manufacturer_websites[manuf.upper()])
                preferred_sites = f"For {manuf} parts, prefer URLs from: {sites}"

            record_info = f"RECORD {i}:"
            pieces = []
            if obj and obj != "nan": pieces.append(f"Product: {obj}")
            if manuf and manuf != "nan": pieces.append(f"Manufacturer: {manuf}")
            if part and part != "nan": pieces.append(f"Part Number: {part}")
            if cat and cat != "nan": pieces.append(f"Category: {cat}")
            if desc and desc != "nan" and len(desc) < 150:
                pieces.append(f"Description: {desc}")
            
            if preferred_sites:
                pieces.append(preferred_sites)
            
            batch_context.append(record_info + "\n" + "\n".join(pieces))
        
        context = "\n\n".join(batch_context)
        
        prompt = f"""
Find official manufacturer information for these {len(rows)} industrial components from their official websites:

{context}

For EACH record above, provide information in this EXACT format with clear separators:

=== RECORD 1 RESULTS ===
MANUFACTURER: [Official company name or NOT_FOUND]
ITEM_ID: [Official part/model number or NOT_FOUND]
ITEM_NAME: [Official product name or NOT_FOUND]
WEBSITE: [Direct product page URL or NOT_FOUND]
WEBSITE_SOURCE: [Website domain name or NOT_FOUND]
VALIDATION: [CONFIRMED/PARTIAL/NOT_FOUND]
========================

=== RECORD 2 RESULTS ===
MANUFACTURER: [Official company name or NOT_FOUND]
ITEM_ID: [Official part/model number or NOT_FOUND]
ITEM_NAME: [Official product name or NOT_FOUND]
WEBSITE: [Direct product page URL or NOT_FOUND]
WEBSITE_SOURCE: [Website domain name or NOT_FOUND]
VALIDATION: [CONFIRMED/PARTIAL/NOT_FOUND]
========================

Continue this exact format for all {len(rows)} records. Be precise and consistent with the separator lines.
Search official manufacturer websites only. If information cannot be verified, use "NOT_FOUND".
"""
        
        print(f"   📤 Batch prompt created: {len(prompt)} characters")
        return prompt, "batch"

    def get_api_parameters(self, level: str) -> dict:
        """API parameters for Perplexity models with batch support"""
        base = {"stream": False, "presence_penalty": 0, "frequency_penalty": 0}
        if level == "simple":
            return {**base, "model": "sonar", "max_tokens": 250,
                    "temperature": 0.05, "top_p": 0.95}
        if level == "complex":
            return {**base, "model": "sonar-reasoning-pro", "max_tokens": 400,
                    "temperature": 0.15, "top_p": 0.90}
        if level == "batch":
            return {**base, "model": "sonar-pro", "max_tokens": 1500,
                    "temperature": 0.10, "top_p": 0.92}
        return {**base, "model": "sonar-pro", "max_tokens": 300,
                "temperature": 0.10, "top_p": 0.92}

    def call_perplexity_api(self, prompt: str, params: dict, retries: int = 3) -> dict:
        """Call Perplexity API with rate limiting and enhanced error handling"""
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        body = {
            **params,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a precise manufacturing data validator. "
                        "Provide only verified, official manufacturer information in the exact format. "
                        "Use clear separators between records. "
                        "If information cannot be verified from official sources, mark as NOT_FOUND."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
        }
        
        self.total_api_calls += 1
        print(f"🌐 Making Perplexity API call #{self.total_api_calls}...")
        
        for attempt in range(retries):
            try:
                r = self.session.post(self.base_url, headers=headers,
                                    json=body, timeout=60)
                if r.status_code == 429:
                    # Exponential backoff for rate limits
                    wait_time = min(RATE_LIMIT_BACKOFF_SECONDS * (2 ** attempt), 300)  # Max 5 minutes
                    logger.warning(f"Rate-limited, sleeping {wait_time} seconds (attempt {attempt + 1})")
                    print(f"⏳ Rate limited, waiting {wait_time} seconds... (attempt {attempt + 1})")
                    time.sleep(wait_time)
                    continue
                    
                r.raise_for_status()
                self.successful_calls += 1
                response_data = r.json()
                content = response_data["choices"][0]["message"]["content"]
                print(f"✅ Perplexity API call successful, response length: {len(content)} chars")
                
                # Rate limiting delay after successful call
                if API_CALL_DELAY_SECONDS > 0:
                    print(f"⏱️ Waiting {API_CALL_DELAY_SECONDS} seconds before next API call...")
                    time.sleep(API_CALL_DELAY_SECONDS)
                
                return {"success": True, "content": content}
                
            except requests.exceptions.RequestException as e:
                logger.warning(f"API attempt {attempt + 1}/{retries} failed: {e}")
                print(f"❌ API attempt {attempt + 1}/{retries} failed: {e}")
                time.sleep(2 ** attempt)
        
        print("❌ All Perplexity API retries failed")
        return {"success": False, "error": "All retries failed", "content": ""}

    def parse_batch_response_enhanced(self, txt: str, expected_records: int) -> List[Dict[str, str]]:
        """Enhanced batch parsing with multiple strategies for better accuracy"""
        results = []
        
        print(f"🔍 Parsing batch response for {expected_records} records...")
        print(f"📄 Response length: {len(txt)} characters")
        
        # Strategy 1: Parse using enhanced separators
        record_sections = re.split(r'===\s*RECORD\s+(\d+)\s+RESULTS\s*===', txt, flags=re.IGNORECASE)
        
        print(f"🔄 Strategy 1: Found {len(record_sections)} sections using enhanced separators")
        
        if len(record_sections) >= 3:
            for i in range(1, len(record_sections), 2):
                if i + 1 < len(record_sections):
                    record_number = record_sections[i]
                    record_content = record_sections[i + 1]
                    
                    record_content = re.sub(r'={20,}.*?$', '', record_content, flags=re.MULTILINE).strip()
                    
                    print(f"   📋 Parsing record {record_number}")
                    record_data = self.parse_single_record(record_content)
                    results.append(record_data)
                    
                    extracted_fields = [k for k, v in record_data.items() if v]
                    print(f"   ✅ Extracted fields: {extracted_fields}")
        
        # Strategy 2: Fallback using original RECORD pattern
        if len(results) < expected_records:
            print(f"🔄 Strategy 2: Fallback parsing (got {len(results)}/{expected_records})")
            
            fallback_sections = re.split(r'RECORD\s+(\d+):', txt, flags=re.IGNORECASE)
            fallback_results = []
            
            for i in range(1, len(fallback_sections), 2):
                if i + 1 < len(fallback_sections):
                    record_content = fallback_sections[i + 1].strip()
                    record_data = self.parse_single_record(record_content)
                    
                    if any(record_data.values()):
                        fallback_results.append(record_data)
            
            if len(fallback_results) > len(results):
                print(f"   ✅ Fallback better: {len(fallback_results)} vs {len(results)}")
                results = fallback_results
        
        # Strategy 3: Manual field extraction
        if len(results) < expected_records:
            print(f"🔄 Strategy 3: Manual extraction (got {len(results)}/{expected_records})")
            
            manufacturers = re.findall(r'MANUFACTURER:\s*(.+)', txt, re.I)
            item_ids = re.findall(r'ITEM_ID:\s*(.+)', txt, re.I)
            item_names = re.findall(r'ITEM_NAME:\s*(.+)', txt, re.I)
            websites = re.findall(r'WEBSITE:\s*(.+)', txt, re.I)
            validations = re.findall(r'VALIDATION:\s*(.+)', txt, re.I)
            
            print(f"   📊 Found: {len(manufacturers)} manufacturers, {len(item_ids)} item_ids, {len(item_names)} names")
            
            manual_results = []
            max_fields = max(len(manufacturers), len(item_ids), len(item_names), len(websites), len(validations))
            
            for i in range(min(max_fields, expected_records)):
                record = {
                    "manufacturer": self.clean_field(manufacturers[i] if i < len(manufacturers) else ""),
                    "item_id": self.clean_field(item_ids[i] if i < len(item_ids) else ""),
                    "item_name": self.clean_field(item_names[i] if i < len(item_names) else ""),
                    "website": self.clean_field(websites[i] if i < len(websites) else ""),
                    "validation": self.clean_field(validations[i] if i < len(validations) else "")
                }
                
                if any(record.values()):
                    manual_results.append(record)
            
            if len(manual_results) > len(results):
                print(f"   ✅ Manual extraction better: {len(manual_results)} records")
                results = manual_results
        
        while len(results) < expected_records:
            print(f"⚠️ Adding empty record {len(results) + 1}")
            results.append({k: "" for k in ["manufacturer", "item_id", "item_name", "website", "validation"]})
        
        total_fields = sum(sum(1 for v in record.values() if v) for record in results)
        success_rate = (total_fields / (expected_records * 5)) * 100
        
        print(f"📈 Parsing complete: {len(results)} records, {total_fields} total fields ({success_rate:.1f}% field completion)")
        
        return results[:expected_records]

    def parse_single_record(self, content: str) -> Dict[str, str]:
        """Parse a single record's content"""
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
                record[field] = self.clean_field(match.group(1))
        
        return record

    def clean_field(self, value: str) -> str:
        """Clean and validate field values"""
        if not value:
            return ""
        
        value = value.strip()
        
        if value.upper() in ["NOT_FOUND", "NOT FOUND", "N/A", "NONE", "UNKNOWN", ""]:
            return ""
        
        return value

    def quality_score(self, original: dict, enriched: dict) -> int:
        """Calculate quality score for enriched data"""
        score = 0
        
        if enriched["manufacturer"]:
            score += 40
            orig_manuf = (original.get("Proposed Manuf Name", "") or
                         original.get("Proposed\nManuf Name", ""))
            if orig_manuf and str(orig_manuf).strip().lower() in enriched["manufacturer"].lower():
                score += 10

        if enriched["item_id"]:
            score += 30
            orig_item = (original.get("Proposed Manuf Item Id", "") or
                        original.get("Proposed\nManuf Item Id", ""))
            if orig_item and str(orig_item).strip().lower() == enriched["item_id"].lower():
                score += 10

        if enriched["item_name"]:
            score += 20

        return min(score, 100)

    def apply_enrichment_to_row(self, df: pd.DataFrame, idx: int, enriched: Dict[str, str], original: dict):
        """Apply enriched data to DataFrame row"""
        print(f"   📝 Updating record {idx}")
        
        if enriched["item_name"]:
            df.at[idx, "Manufacturer Item Name"] = enriched["item_name"]
            print(f"      ✅ Item Name: {enriched['item_name'][:50]}...")
        
        if enriched["item_id"]:
            df.at[idx, "Manufacturer Item Id"] = enriched["item_id"]
            df.at[idx, "Manufacturer Item Id Verified"] = "YES"
            df.at[idx, "Found Item Id using Perplexity"] = enriched["item_id"]
            print(f"      ✅ Item ID: {enriched['item_id']}")
        
        if enriched["website"]:
            df.at[idx, "Search_URL"] = enriched["website"]
            print(f"      ✅ Website: {enriched['website'][:50]}...")

        qscore = self.quality_score(original, enriched)
        
        df.at[idx, "Validated"] = (
            "YES" if enriched["validation"].upper() == "CONFIRMED" else "Sagar"
        )
        
        if qscore >= 80:
            quality = "High"
        elif qscore >= 50:
            quality = "Medium"
        else:
            quality = "Low"
        
        df.at[idx, "Data Quality"] = quality
        df.at[idx, "Use For Research"] = "yes"
        df.at[idx, "Source Data"] = "Bluestar" if qscore >= 90 else "K-9"
        
        print(f"      📊 Quality Score: {qscore} ({quality})")

    # ──────────── BATCH PROCESSING WORKFLOW ────────────

    def add_to_processing_queue(self, index, row):
        """Add record to processing queue"""
        record_data = {
            "index": index,
            "Object Name": str(row.get("Object Name", "")).strip(),
            "Proposed Manuf Name": str(row.get("Proposed Manuf Name", "") or 
                                     row.get("Proposed\nManuf Name", "")).strip(),
            "Proposed Manuf Item Id": str(row.get("Proposed Manuf Item Id", "") or
                                        row.get("Proposed\nManuf Item Id", "")).strip(),
            "Text": str(row.get("Text", "")).strip(),
            "Classification": str(row.get("Classification", "")).strip()
        }
        self.processing_queue.append(record_data)
        print(f"   📥 Added record {index + 1} to processing queue (Queue size: {len(self.processing_queue)})")

    def process_batch(self, batch_records):
        """Process a batch of records through Perplexity API"""
        if not batch_records:
            return []

        print(f"\n🤖 Processing batch with {len(batch_records)} records")
        
        # Create batch prompt
        prompt, level = self.create_batch_query(batch_records)
        
        # Call Perplexity API
        result = self.call_perplexity_api(prompt, self.get_api_parameters(level))
        
        if result["success"]:
            # Parse response
            parsed_results = self.parse_batch_response_enhanced(result["content"], len(batch_records))
            
            print(f"   📈 Batch processing results:")
            successful_results = []
            failed_indices = []
            
            for i, (record_data, parsed_result) in enumerate(zip(batch_records, parsed_results)):
                if any(parsed_result.values()):  # If any field has data
                    # Update the dataframe with results
                    index = record_data["index"]
                    
                    # Apply enrichment to dataframe
                    self.apply_enrichment_to_row(
                        self.master_df, index, parsed_result, record_data
                    )
                    successful_results.append(record_data)
                    
                    print(f"   ✅ Record {i+1}: Successfully enriched")
                else:
                    failed_indices.append(i)
                    print(f"   ❌ Record {i+1}: No data found, adding to retry queue")
            
            # Return indices of failed records for retry processing
            failed_records = [batch_records[i] for i in failed_indices]
            return failed_records
        else:
            print(f"   ❌ API call failed: {result.get('error', 'Unknown error')}")
            return batch_records  # Return all records for retry

    def process_queue(self):
        """Process all records in processing queue in batches"""
        if not self.processing_queue:
            return

        print(f"\n🤖 Processing queue with {len(self.processing_queue)} records")
        print(f"📦 Batch size: {BATCH_SIZE}")
        print(f"⏱️ API delay: {API_CALL_DELAY_SECONDS} seconds between calls")
        
        while self.processing_queue:
            # Take a batch from the queue
            batch = self.processing_queue[:BATCH_SIZE]
            self.processing_queue = self.processing_queue[BATCH_SIZE:]
            
            print(f"\n📊 Processing batch of {len(batch)} records...")
            
            # Process batch through Perplexity API
            failed_records = self.process_batch(batch)
            
            # Add failed records to retry queue
            self.retry_queue.extend(failed_records)
            
            self.batch_calls += 1
            
            # Short delay between batches
            if self.processing_queue:
                print(f"⏳ Brief pause between batches...")
                time.sleep(2)
        
        print(f"✅ Processing queue complete. {len(self.retry_queue)} records queued for retry")

    def process_retry_queue(self):
        """Process retry queue for records that failed initial processing"""
        if not self.retry_queue:
            return

        print(f"\n🔄 Processing retry queue with {len(self.retry_queue)} records")
        print("🎯 Attempting to process previously failed records...")

        retry_success = 0
        while self.retry_queue:
            # Take a batch from retry queue
            batch = self.retry_queue[:BATCH_SIZE]
            self.retry_queue = self.retry_queue[BATCH_SIZE:]
            
            print(f"\n📊 Retry batch of {len(batch)} records...")
            
            # Process batch through Perplexity API
            still_failed_records = self.process_batch(batch)
            
            retry_success += (len(batch) - len(still_failed_records))
            
            # For permanently failed records, mark them in dataframe
            for record_data in still_failed_records:
                index = record_data["index"]
                self.master_df.at[index, "Note"] = "Failed after retry"
                self.master_df.at[index, "Data Quality"] = "Low"
                print(f"   ❌ Record {index + 1}: Permanently failed")
            
            # Short delay between retry batches
            if self.retry_queue:
                time.sleep(2)

        print(f"✅ Retry queue processing complete. {retry_success} records recovered on retry.")

    # ──────────── MULTI-MANUFACTURER PROCESSING ────────────

    def load_and_validate_excel(self, path: str, allowed_manufacturers: Optional[List[str]] = None, 
                               record_limit: Optional[int] = None) -> Optional[pd.DataFrame]:
        """Load and validate Excel with manufacturer filtering"""
        try:
            df = pd.read_excel(path, engine="openpyxl")
            logging.info(f"Total records in file: {len(df)}")
        except Exception as e:
            logger.error("Excel load error: %s", e)
            return None

        # Add needed columns
        needed = [
            "Unnamed: 0", "Object ID", "Object Name",
            "Manufacturer Item Id", "Manufacturer Item Id Verified",
            "Manufacturer Item Name", "Text", "Classification",
            "Proposed\nManuf Item Id", "Proposed\nManuf Item Id Verified",
            "Proposed\nManuf Name", "Validated", "Note", "Object Status",
            "Supplier Number", "Supplier Name", "Data Quality",
            "Use For Research", "Source Data"
        ]

        for col in needed:
            if col not in df.columns:
                df[col] = "Low" if col == "Data Quality" else ""

        # Add Perplexity columns
        if "Found Item Id using Perplexity" not in df.columns:
            df["Found Item Id using Perplexity"] = ""
        if "Search_URL" not in df.columns:
            df["Search_URL"] = ""

        df["Data Quality"] = df["Data Quality"].astype(str).fillna("Low")
        df["Validated"] = df["Validated"].astype(str).fillna("")

        # Normalize manufacturer columns
        for col in df.columns:
            if "manufacturer" in str(col).lower() and "name" in str(col).lower():
                df[col] = (
                    df[col].astype(str)
                    .str.replace(r"\s+", " ", regex=True)
                    .str.strip()
                )

        # Filter by manufacturers if specified
        if allowed_manufacturers:
            manuf_column = self.find_manufacturer_column(df)
            if manuf_column:
                pattern = "|".join(re.escape(m.strip().upper()) for m in allowed_manufacturers)
                mask = (
                    df[manuf_column]
                    .astype(str)
                    .str.replace(r"\s+", " ", regex=True)
                    .str.strip()
                    .str.upper()
                    .str.contains(pattern, na=False)
                )
                df = df[mask]
                logging.info(f"Filtered records for manufacturers {allowed_manufacturers}: {len(df)}")

        # Apply record limit
        if record_limit:
            df = df.head(record_limit)

        # Reset index to avoid issues
        df.reset_index(drop=True, inplace=True)
        logging.info(f"Final dataframe size after processing: {len(df)}")

        return df

    def process_manufacturer_data(self, df: pd.DataFrame):
        """Process all records in the dataframe"""
        if df is None or len(df) == 0:
            logging.error("No data to process")
            return

        self.master_df = df.copy()
        
        print(f"\n📊 Processing {len(df)} records")
        
        # Initialize queues
        self.processing_queue = []
        self.retry_queue = []
        
        # Add all records to processing queue
        for idx, row in df.iterrows():
            self.add_to_processing_queue(idx, row)
        
        # Process main queue
        print(f"\n🎬 STARTING BATCH PROCESSING...")
        self.process_queue()
        
        # Process retry queue
        print(f"\n🔄 STARTING RETRY PROCESSING...")
        self.process_retry_queue()
        
        return self.master_df

    def process_multiple_manufacturers(self, manufacturers_array: List[str], input_file: str,
                                     record_limit_per_manufacturer: Optional[int] = None):
        """Process multiple manufacturers sequentially with batch processing"""
        print(f"\n🏭 MULTI-MANUFACTURER BATCH PROCESSING INITIATED")
        print(f"📋 Manufacturers to process: {manufacturers_array}")
        print(f"📊 Max records per manufacturer: {record_limit_per_manufacturer or 'ALL'}")
        print(f"⚡ API delay: {API_CALL_DELAY_SECONDS} seconds between Perplexity calls")
        print(f"📦 Batch size: {BATCH_SIZE}")
        
        # Initialize overall tracking
        self.overall_stats = {
            'total_manufacturers': len(manufacturers_array),
            'completed_manufacturers': 0,
            'total_records_processed': 0,
            'total_successful_enrichments': 0,
            'start_time': time.time(),
            'manufacturer_results': []
        }
        
        # Load master dataframe once to check counts
        master_df = pd.read_excel(input_file)
        print(f"✅ Loaded {len(master_df):,} total records from Excel")
        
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
                    'successful_enrichments': 0,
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
                
                # Load and filter data for this specific manufacturer
                df = self.load_and_validate_excel(
                    input_file, 
                    allowed_manufacturers=[manufacturer],
                    record_limit=records_to_process
                )
                
                if df is not None and len(df) > 0:
                    print(f"🎯 Processing {len(df):,} records for {manufacturer}")
                    
                    # Process records for this manufacturer
                    result_df = self.process_manufacturer_data(df)
                    
                    manufacturer_processing_time = time.time() - manufacturer_start_time
                    
                    # Calculate success metrics
                    total_processed = len(result_df)
                    successful_enrichments = len(result_df[result_df['Found Item Id using Perplexity'].notna() & 
                                                          (result_df['Found Item Id using Perplexity'] != '')])
                    success_rate = (successful_enrichments / total_processed * 100) if total_processed > 0 else 0
                    
                    # Update overall statistics
                    self.overall_stats['completed_manufacturers'] += 1
                    self.overall_stats['total_records_processed'] += total_processed
                    self.overall_stats['total_successful_enrichments'] += successful_enrichments
                    
                    # Generate output filename for this manufacturer
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    output_file = f"enriched_{manufacturer}_{timestamp}.xlsx"
                    
                    # Save results
                    self.save_results(result_df, output_file)
                    
                    # Store manufacturer-specific results
                    self.overall_stats['manufacturer_results'].append({
                        'manufacturer': manufacturer,
                        'total_records': total_records_for_manuf,
                        'processed_records': total_processed,
                        'successful_enrichments': successful_enrichments,
                        'success_rate': success_rate,
                        'processing_time': manufacturer_processing_time,
                        'output_file': output_file,
                        'status': 'COMPLETED'
                    })
                    
                    print(f"✅ {manufacturer} processing completed successfully!")
                    print(f"📄 Output file: {output_file}")
                    print(f"📊 Processed: {total_processed:,} records")
                    print(f"✅ Enriched: {successful_enrichments:,} records")
                    print(f"📈 Success rate: {success_rate:.1f}%")
                    print(f"⏱️ Time: {manufacturer_processing_time/60:.1f} minutes")
                    
                else:
                    print(f"❌ No data loaded for {manufacturer}")
                    self.overall_stats['manufacturer_results'].append({
                        'manufacturer': manufacturer,
                        'total_records': total_records_for_manuf,
                        'processed_records': 0,
                        'successful_enrichments': 0,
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
                    'successful_enrichments': 0,
                    'processing_time': 0,
                    'output_file': None,
                    'status': 'ERROR',
                    'error': str(e)
                })
        
        # Final summary
        self.print_final_summary()
        return self.overall_stats

    def save_results(self, df: pd.DataFrame, output_file: str):
        """Save results to Excel file"""
        try:
            # Define column order
            order = [
                "Unnamed: 0", "Object ID", "Object Name",
                "Manufacturer Item Id", "Manufacturer Item Id Verified",
                "Manufacturer Item Name", "Text", "Classification",
                "Proposed\nManuf Item Id", "Proposed\nManuf Item Id Verified",
                "Proposed\nManuf Name", "Validated", "Note", "Object Status",
                "Supplier Number", "Supplier Name", "Data Quality",
                "Use For Research", "Source Data",
                "Found Item Id using Perplexity", "Search_URL"
            ]

            # Ensure all columns exist
            for col in order:
                if col not in df.columns:
                    df[col] = ""

            # Reorder columns
            df = df[order]
            
            # Save to Excel
            df.to_excel(output_file, index=False, engine="openpyxl")
            print(f"💾 Results saved to: {output_file}")
            
        except Exception as e:
            logging.error(f"Error saving results to {output_file}: {e}")

    def print_final_summary(self):
        """Print comprehensive final summary"""
        total_time = time.time() - self.overall_stats['start_time']
        
        print(f"\n" + "="*100)
        print(f"🎉 MULTI-MANUFACTURER BATCH PROCESSING COMPLETED!")
        print(f"="*100)
        
        print(f"📊 OVERALL STATISTICS:")
        print(f"   🏭 Total manufacturers: {self.overall_stats['total_manufacturers']}")
        print(f"   ✅ Successfully completed: {self.overall_stats['completed_manufacturers']}")
        print(f"   📋 Total records processed: {self.overall_stats['total_records_processed']:,}")
        print(f"   🎯 Total successful enrichments: {self.overall_stats['total_successful_enrichments']:,}")
        
        if self.overall_stats['total_records_processed'] > 0:
            overall_success_rate = (self.overall_stats['total_successful_enrichments'] / 
                                  self.overall_stats['total_records_processed']) * 100
            print(f"   📈 Overall success rate: {overall_success_rate:.1f}%")
        
        print(f"   ⏱️ Total processing time: {total_time/60:.1f} minutes")
        print(f"   🔧 Total API calls: {self.total_api_calls}")
        print(f"   ✅ Successful API calls: {self.successful_calls}")
        print(f"   📦 Batch API calls: {self.batch_calls}")
        print(f"   ⚡ API delay setting: {API_CALL_DELAY_SECONDS} seconds")
        
        print(f"\n📋 MANUFACTURER-BY-MANUFACTURER RESULTS:")
        print(f"{'Manufacturer':<20} {'Status':<10} {'Records':<8} {'Enriched':<8} {'Rate':<6} {'Time':<8} {'Output File'}")
        print("-" * 100)
        
        for result in self.overall_stats['manufacturer_results']:
            status = result['status']
            records = f"{result['processed_records']:,}"
            enriched = f"{result['successful_enrichments']:,}"
            rate = f"{result.get('success_rate', 0):.1f}%" if result['processed_records'] > 0 else "N/A"
            time_str = f"{result['processing_time']/60:.1f}m"
            output = result.get('output_file', 'N/A')[:25] + "..." if result.get('output_file') and len(result.get('output_file', '')) > 25 else result.get('output_file', 'N/A')
            
            print(f"{result['manufacturer']:<20} {status:<10} {records:<8} {enriched:<8} {rate:<6} {time_str:<8} {output}")
        
        print(f"\n🎯 All output files are saved in the current directory")
        print(f"📝 Check manufacturer_enrichment.log for detailed processing logs")
        print("="*100)

# ─────────────────────────────── MAIN FUNCTION ────────────────────────────────

def main():
    """Main function for multi-manufacturer batch processing"""
    load_dotenv()
    API_KEY = os.getenv("PERPLEXITY_API_KEY")
    INPUT_FILE = "COTs Data Cleanup - 2025 R1.xlsx"
    
    print("🚀 Starting Multi-Manufacturer Batch Processing with Perplexity AI...")
    print("📋 Features:")
    print("   🔄 Batch processing with retry queue")
    print("   ⚡ API rate limiting with configurable delays")
    print("   🏭 Multi-manufacturer sequential processing")
    print("   📊 Dynamic record count calculation")
    print("   🔄 Automatic retry for failed records")
    print("   💾 Individual output files per manufacturer")
    print(f"   📦 Batch size: {BATCH_SIZE}")
    print(f"   ⏱️ API delay: {API_CALL_DELAY_SECONDS} seconds between calls")

    if not API_KEY:
        API_KEY = input("Enter PERPLEXITY_API_KEY: ").strip() or exit()

    if not os.path.exists(INPUT_FILE):
        print(f"ERROR: {INPUT_FILE} not found")
        return

    enricher = BatchManufacturerEnricher(API_KEY)

    # 🔧 CONFIGURATION
    manufacturers_array = MANUFACTURERS_ARRAY
    record_limit_per_manufacturer = None  # Set to None for all records

    print(f"\n📋 Configuration:")
    print(f"   Input File: {INPUT_FILE}")
    print(f"   Manufacturers: {len(manufacturers_array)} total")
    print(f"   Manufacturers list: {manufacturers_array}")
    print(f"   Record Limit per Manufacturer: {record_limit_per_manufacturer or 'ALL'}")
    print(f"   Batch Size: {BATCH_SIZE}")
    print(f"   API Call Delay: {API_CALL_DELAY_SECONDS} seconds")

    # Confirm before starting
    if input(f"\n🚀 Start multi-manufacturer batch processing for {len(manufacturers_array)} manufacturers? (y/N): ").lower() != "y":
        print("❌ Processing cancelled by user")
        return

    # Process all manufacturers
    final_results = enricher.process_multiple_manufacturers(
        manufacturers_array=manufacturers_array,
        input_file=INPUT_FILE,
        record_limit_per_manufacturer=record_limit_per_manufacturer
    )
    
    if final_results:
        print(f"\n🎉 Multi-manufacturer batch processing completed!")
        print(f"📊 Check the summary above for detailed results")
    else:
        print("❌ Multi-manufacturer batch processing failed")

if __name__ == "__main__":
    try:
        import openpyxl  # noqa: F401
    except ImportError:
        print("pip install pandas requests openpyxl python-dotenv")
        exit(1)
    main()
