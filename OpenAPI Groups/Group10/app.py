import os, re, time, logging, requests
from datetime import datetime
from typing import Dict, Tuple, Optional, List
from dotenv import load_dotenv
import pandas as pd
import threading

# ────────────────────────── GLOBAL CONFIGURATION ─────────────────────────

BATCH_SIZE = 10  # OpenAI API batch size (multiple records per API call)
CHUNK_SIZE = 10  # Records per chunk
MAX_WORKERS = 1  # Sequential processing

# 🔧 API RATE LIMITING CONFIGURATION
API_CALL_DELAY_SECONDS = 5  # Delay between API calls (5 or 10 seconds)
RATE_LIMIT_BACKOFF_SECONDS = 60  # Wait time when rate limited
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

class BatchProcessingEnricher:
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.base_url = "https://api.openai.com/v1/chat/completions"
        self.session = requests.Session()
        self.total_api_calls = 0
        self.successful_calls = 0
        self.batch_calls = 0
        self.individual_calls = 0
        
        # Sequential processing control
        self.current_batch = 0
        self.batch_lock = threading.Condition()
        self.master_df = pd.DataFrame()
        
        # Overall progress tracking
        self.overall_stats = {
            'total_manufacturers': 0,
            'completed_manufacturers': 0,
            'total_records_processed': 0,
            'total_successful_enrichments': 0,
            'start_time': None
        }

    # [Previous methods remain the same - create_batch_query, get_api_parameters, call_openai_api, etc.]
    def create_batch_query(self, rows: List[dict]) -> Tuple[str, str]:
        """Create a batch query for multiple records - MAIN METHOD FOR BATCH PROCESSING"""

        print(f"🔄 Creating batch prompt for {len(rows)} records")

        batch_context = []
        for i, row in enumerate(rows, 1):
            obj = str(row.get("Object Name", "")).strip()

            # 🎯 SPECIFICALLY look for Proposed Manufacturer Name columns
            manuf = str(
                row.get("Proposed Manufacturer Name", "") or
                row.get("Proposed\nManuf Name", "") or
                row.get("Proposed Manuf Name", "")
            ).strip()

            part = str(row.get("Proposed Manuf Item Id", "") or
                      row.get("Proposed\nManuf Item Id", "")).strip()
            desc = str(row.get("Text", "")).strip()
            cat = str(row.get("Classification", "")).strip()

            print(f"   📝 Record {i}: {part} ({manuf})")

            record_info = f"RECORD {i}:"
            pieces = []
            if obj and obj != "nan": pieces.append(f"Product: {obj}")
            if manuf and manuf != "nan": pieces.append(f"Manufacturer: {manuf}")
            if part and part != "nan": pieces.append(f"Part Number: {part}")
            if cat and cat != "nan": pieces.append(f"Category: {cat}")
            if desc and desc != "nan" and len(desc) < 150:
                pieces.append(f"Description: {desc}")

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
                VALIDATION: [CONFIRMED/PARTIAL/NOT_FOUND]
                ========================

                === RECORD 2 RESULTS ===
                MANUFACTURER: [Official company name or NOT_FOUND]
                ITEM_ID: [Official part/model number or NOT_FOUND]
                ITEM_NAME: [Official product name or NOT_FOUND]
                WEBSITE: [Direct product page URL or NOT_FOUND]
                VALIDATION: [CONFIRMED/PARTIAL/NOT_FOUND]
                ========================

                Continue this exact format for all {len(rows)} records. Be precise and consistent with the separator lines.
                Search official manufacturer websites only. If information cannot be verified, use "NOT_FOUND".
                """

        print(f"   📤 Batch prompt created: {len(prompt)} characters")
        return prompt, "batch"

    def get_api_parameters(self, level: str) -> dict:
        """Updated parameters for OpenAI models"""
        base = {"stream": False, "presence_penalty": 0, "frequency_penalty": 0}
        if level == "simple":
            return {**base, "model": "gpt-4o-mini", "max_tokens": 250,
                    "temperature": 0.05, "top_p": 0.95}
        if level == "complex":
            return {**base, "model": "gpt-4o", "max_tokens": 400,
                    "temperature": 0.15, "top_p": 0.90}
        if level == "batch":
            return {**base, "model": "gpt-4o", "max_tokens": 1500,
                    "temperature": 0.10, "top_p": 0.92}
        return {**base, "model": "gpt-4o", "max_tokens": 300,
                "temperature": 0.10, "top_p": 0.92}

    def call_openai_api(self, prompt: str, params: dict, retries: int = 3) -> dict:
        """Updated method to call OpenAI API with configurable delay"""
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
                        "Search and provide verified information about industrial components "
                        "in the exact format requested. Use clear separators between records. "
                        "If information cannot be verified, mark as NOT_FOUND."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
        }

        self.total_api_calls += 1
        print(f"🌐 Making OpenAI API call #{self.total_api_calls}...")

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
                print(f"✅ OpenAI API call successful, response length: {len(content)} chars")

                # 🔧 CONFIGURABLE DELAY AFTER SUCCESSFUL API CALL
                if API_CALL_DELAY_SECONDS > 0:
                    print(f"⏱️ Waiting {API_CALL_DELAY_SECONDS} seconds before next API call...")
                    time.sleep(API_CALL_DELAY_SECONDS)

                return {"success": True, "content": content}

            except requests.exceptions.RequestException as e:
                logger.warning("API attempt %s/%s failed: %s", attempt + 1, retries, e)
                print(f"❌ API attempt {attempt + 1}/{retries} failed: {e}")
                time.sleep(2 ** attempt)

        print("❌ All API retries failed")
        return {"success": False, "error": "All retries failed", "content": ""}

    
    # [Include all other existing methods: parse_batch_response_enhanced, parse_single_record, etc.]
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
        score = 0
        
        if enriched["manufacturer"]:
            score += 40
            # 🎯 SPECIFICALLY look for Proposed Manufacturer Name
            orig_manuf = (
                original.get("Proposed Manufacturer Name", "") or
                original.get("Proposed\nManuf Name", "") or
                original.get("Proposed Manuf Name", "")
            )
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
            df.at[idx, "Found Item Id using OpenAI"] = enriched["item_id"]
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

    def wait_for_batch_turn(self, batch_id: int):
        """Wait for this batch's turn to process and write"""
        with self.batch_lock:
            while batch_id != self.current_batch:
                print(f"⏳ Batch {batch_id} waiting for batch {self.current_batch} to complete...")
                self.batch_lock.wait()

    def complete_batch_and_notify(self, batch_id: int):
        """Mark batch as complete and notify next batch"""
        with self.batch_lock:
            print(f"✅ Batch {batch_id} completed and written to file")
            self.current_batch += 1
            self.batch_lock.notify_all()

    def process_batch_chunk(self, batch_id: int, chunk_df: pd.DataFrame, output_file: str):
        """Process a chunk using batch processing"""
        
        self.wait_for_batch_turn(batch_id)
        
        print(f"\n📦 PROCESSING BATCH {batch_id}")
        print(f"   Records: {len(chunk_df)}")
        if len(chunk_df) > 0:
            print(f"   Index range: {chunk_df.index[0]} to {chunk_df.index[-1]}")
        
        start_time = time.time()
        
        try:
            success_count = self.process_chunk_with_batches(chunk_df)
            
            processing_time = time.time() - start_time
            success_rate = (success_count / len(chunk_df)) * 100
            
            self.append_to_master_file(chunk_df, output_file, batch_id)
            
            print(f"   ⏱️ Processing time: {processing_time:.1f} seconds")
            print(f"   📈 Success rate: {success_rate:.1f}% ({success_count}/{len(chunk_df)})")
            print(f"   💾 Written to: {output_file}")
            
            self.complete_batch_and_notify(batch_id)
            
            return {
                'batch_id': batch_id,
                'success_count': success_count,
                'total_records': len(chunk_df),
                'processing_time': processing_time,
                'success': True
            }
            
        except Exception as e:
            logger.error(f"Error processing batch {batch_id}: {e}")
            print(f"   ❌ Batch {batch_id} failed: {e}")
            
            self.complete_batch_and_notify(batch_id)
            
            return {
                'batch_id': batch_id,
                'success_count': 0,
                'total_records': len(chunk_df),
                'processing_time': time.time() - start_time,
                'success': False,
                'error': str(e)
            }

    def process_chunk_with_batches(self, df: pd.DataFrame) -> int:
        """Process chunk records using batch API calls"""
        indices_to_process = list(df.index)
        success_count = 0

        print(f"   🔄 Processing {len(indices_to_process)} records with batch size {BATCH_SIZE}")

        for i in range(0, len(indices_to_process), BATCH_SIZE):
            batch_indices = indices_to_process[i:i + BATCH_SIZE]
            batch_num = (i // BATCH_SIZE) + 1

            print(f"\n   📊 API Batch {batch_num}: Processing {len(batch_indices)} records")

            rows = [df.loc[idx].to_dict() for idx in batch_indices]

            prompt, level = self.create_batch_query(rows)

            result = self.call_openai_api(prompt, self.get_api_parameters(level))

            if result["success"]:
                batch_results = self.parse_batch_response_enhanced(result["content"], len(batch_indices))

                batch_success = 0
                for idx, enriched_data in zip(batch_indices, batch_results):
                    original_row = df.loc[idx].to_dict()

                    if any(enriched_data.values()):
                        self.apply_enrichment_to_row(df, idx, enriched_data, original_row)
                        batch_success += 1

                success_count += batch_success
                self.batch_calls += 1

                print(f"   ✅ Batch {batch_num} successful: {batch_success}/{len(batch_indices)} records enriched")

            else:
                print(f"   ❌ Batch {batch_num} failed: {result.get('error', 'Unknown error')}")

            # 🔧 NO ADDITIONAL DELAY HERE - it's handled in call_openai_api method

        return success_count

    
    def append_to_master_file(self, chunk_df: pd.DataFrame, output_file: str, batch_id: int):
        """Append processed chunk to master file"""
        
        order = [
            "Unnamed: 0", "Object ID", "Object Name",
            "Manufacturer Item Id", "Manufacturer Item Id Verified",
            "Manufacturer Item Name", "Text", "Classification",
            "Proposed\nManuf Item Id", "Proposed\nManuf Item Id Verified",
            "Proposed\nManuf Name", "Validated", "Note", "Object Status",
            "Supplier Number", "Supplier Name", "Data Quality",
            "Use For Research", "Source Data",
            "Found Item Id using OpenAI", "Search_URL"
        ]
        
        for col in order:
            if col not in chunk_df.columns:
                chunk_df[col] = ""
        
        chunk_df = chunk_df[order]
        
        if batch_id == 0:
            chunk_df.to_excel(output_file, index=False, engine="openpyxl")
            self.master_df = chunk_df.copy()
            print(f"   📄 Created new file: {output_file}")
        else:
            self.master_df = pd.concat([self.master_df, chunk_df], ignore_index=True)
            self.master_df.to_excel(output_file, index=False, engine="openpyxl")
            print(f"   📄 Appended to file: {output_file} (Total: {len(self.master_df)} records)")

    def process_with_batch_prompts(self, df: pd.DataFrame, output_file: str = None):
        """Main method for batch prompt processing"""
        
        if output_file is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_file = f"batch_prompt_processing_{timestamp}.xlsx"
        
        total_records = len(df)
        total_chunks = (total_records + CHUNK_SIZE - 1) // CHUNK_SIZE
        
        print(f"\n🚀 OPENAI BATCH PROMPT PROCESSING")
        print(f"📊 Total records: {total_records:,}")
        print(f"📦 Chunk size: {CHUNK_SIZE}")
        print(f"⚡ API batch size: {BATCH_SIZE}")
        print(f"📁 Total chunks: {total_chunks}")
        print(f"🎯 Processing mode: OpenAI Batch prompts (multiple records per API call)")
        print(f"📄 Output file: {output_file}")
        
        # Reset state
        self.current_batch = 0
        self.master_df = pd.DataFrame()
        
        # Process chunks
        threads = []
        batch_results = []
        
        print(f"\n🎬 STARTING OPENAI BATCH PROMPT PROCESSING...")
        
        for i in range(total_chunks):
            start_idx = i * CHUNK_SIZE
            end_idx = min(start_idx + CHUNK_SIZE, total_records)
            chunk_df = df.iloc[start_idx:end_idx].copy()
            
            def process_wrapper(batch_id=i, chunk=chunk_df):
                result = self.process_batch_chunk(batch_id, chunk, output_file)
                batch_results.append(result)
            
            thread = threading.Thread(target=process_wrapper)
            threads.append(thread)
            thread.start()
        
        for thread in threads:
            thread.join()
        
        # Calculate results
        total_success = sum(r['success_count'] for r in batch_results if r['success'])
        total_processed = sum(r['total_records'] for r in batch_results)
        total_time = sum(r['processing_time'] for r in batch_results)
        final_success_rate = (total_success / total_processed * 100) if total_processed > 0 else 0
        
        print(f"\n🎉 PROCESSING COMPLETED!")
        print(f"📊 Total records processed: {total_processed:,}")
        print(f"✅ Successfully enriched: {total_success:,}")
        print(f"📈 Overall success rate: {final_success_rate:.1f}%")
        print(f"⏱️ Total processing time: {total_time/60:.1f} minutes")
        print(f"🔧 API calls: {self.batch_calls} batch calls, {self.successful_calls} total successful")
        print(f"💾 Final file: {output_file}")
        
        return {
            'output_file': output_file,
            'total_processed': total_processed,
            'successful_enrichments': total_success,
            'success_rate': final_success_rate,
            'processing_time': total_time
        }

    def load_and_validate_excel(self, path: str) -> Optional[pd.DataFrame]:
        try:
            df = pd.read_excel(path, engine="openpyxl")
        except Exception as e:
            logger.error("Excel load error: %s", e)
            return None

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

        df["Data Quality"] = df["Data Quality"].astype(str).fillna("Low")
        df["Validated"] = df["Validated"].astype(str).fillna("")

        for col in df.columns:
            if "manufacturer" in str(col).lower() and "name" in str(col).lower():
                df[col] = (
                    df[col].astype(str)
                    .str.replace(r"\s+", " ", regex=True)
                    .str.strip()
                )
        return df

    def filter_manufacturers(self, df: pd.DataFrame, manufacturers: List[str]) -> Tuple[pd.DataFrame, str]:
        """Filter dataframe for specified manufacturers using ONLY Proposed Manufacturer Name column"""

        # 🎯 HARDCODED to use only "Proposed Manufacturer Name" column
        possible_columns = [
            "Proposed Manufacturer Name",
            "Proposed\nManuf Name",  # Handle newline version
            "Proposed Manuf Name"   # Handle without newline
        ]

        manuf_column = None

        # Find the specific proposed manufacturer column
        for col_name in possible_columns:
            if col_name in df.columns:
                manuf_column = col_name
                break
            
        if not manuf_column:
            available_cols = list(df.columns)
            raise ValueError(f"Required column 'Proposed Manufacturer Name' not found. Available columns: {available_cols}")

        logger.info(f"Using SPECIFIC manufacturer column: {repr(manuf_column)}")
        print(f"🎯 Filtering using column: {repr(manuf_column)}")

        # Create regex pattern for multiple manufacturers
        pattern = "|".join(re.escape(m.strip().upper()) for m in manufacturers)

        # Apply filtering mask
        mask = (
            df[manuf_column]
            .astype(str)
            .str.replace(r"\s+", " ", regex=True)
            .str.strip()
            .str.upper()
            .str.contains(pattern, na=False)
        )

        filtered_df = df[mask]
        logger.info(f"Filtered records for manufacturers {manufacturers} using {manuf_column}: {len(filtered_df)}")

        return filtered_df, manuf_column
    # ──────────── NEW: MULTI-MANUFACTURER PROCESSING ────────────

    def get_manufacturer_record_count(self, df: pd.DataFrame, manufacturer: str) -> int:
        """Dynamically calculate record count for a specific manufacturer using ONLY Proposed Manufacturer Name"""

        # 🎯 HARDCODED to use only "Proposed Manufacturer Name" column
        possible_columns = [
            "Proposed Manufacturer Name",
            "Proposed\nManuf Name",  # Handle newline version
            "Proposed Manuf Name"   # Handle without newline
        ]

        manuf_column = None

        # Find the specific proposed manufacturer column
        for col_name in possible_columns:
            if col_name in df.columns:
                manuf_column = col_name
                break
            
        if manuf_column:
            mask = (
                df[manuf_column]
                .astype(str)
                .str.replace(r"\s+", " ", regex=True)
                .str.strip()
                .str.upper()
                .str.contains(manufacturer.upper(), na=False)
            )
            count = len(df[mask])
            print(f"📊 Found {count:,} records for '{manufacturer}' in column '{manuf_column}'")
            return count
        else:
            print(f"⚠️ 'Proposed Manufacturer Name' column not found in dataframe")
            return 0
    
    def process_multiple_manufacturers(self, manufacturers_array: List[str], input_file: str, 
                                     max_records_per_manufacturer: Optional[int] = None):
        """
        Process multiple manufacturers automatically with dynamic length calculation
        
        Args:
            manufacturers_array: List of manufacturer names to process
            input_file: Path to input Excel file
            max_records_per_manufacturer: Optional limit per manufacturer (None for all records)
        """
        
        print(f"\n🏭 MULTI-MANUFACTURER PROCESSING INITIATED")
        print(f"📋 Manufacturers to process: {manufacturers_array}")
        print(f"📁 Input file: {input_file}")
        print(f"📊 Max records per manufacturer: {max_records_per_manufacturer or 'ALL'}")
        
        if not os.path.exists(input_file):
            print(f"❌ ERROR: {input_file} not found")
            return None
        
        # Initialize overall tracking
        self.overall_stats = {
            'total_manufacturers': len(manufacturers_array),
            'completed_manufacturers': 0,
            'total_records_processed': 0,
            'total_successful_enrichments': 0,
            'start_time': time.time(),
            'manufacturer_results': []
        }
        
        # Load master dataframe once
        master_df = self.load_and_validate_excel(input_file)
        if master_df is None:
            print("❌ Failed to load Excel file")
            return None
        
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
            if max_records_per_manufacturer and max_records_per_manufacturer < total_records_for_manuf:
                records_to_process = max_records_per_manufacturer
                print(f"🔒 Limited to {records_to_process:,} records per manufacturer setting")
            
            # Filter data for this manufacturer
            try:
                filtered_df, manuf_column = self.filter_manufacturers(master_df, [manufacturer])
                
                # Apply record limit
                work_df = filtered_df.head(records_to_process).copy()
                
                print(f"🎯 Processing {len(work_df):,} records for {manufacturer}")
                
                # Generate output filename for this manufacturer
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                output_file = f"{manufacturer}_{timestamp}_processed.xlsx"
                
                # Process this manufacturer
                print(f"🚀 Starting processing for {manufacturer}...")
                manufacturer_start_time = time.time()
                
                result = self.process_with_batch_prompts(work_df, output_file)
                
                manufacturer_processing_time = time.time() - manufacturer_start_time
                
                if result:
                    # Update overall statistics
                    self.overall_stats['completed_manufacturers'] += 1
                    self.overall_stats['total_records_processed'] += result['total_processed']
                    self.overall_stats['total_successful_enrichments'] += result['successful_enrichments']
                    
                    # Store manufacturer-specific results
                    self.overall_stats['manufacturer_results'].append({
                        'manufacturer': manufacturer,
                        'total_records': total_records_for_manuf,
                        'processed_records': result['total_processed'],
                        'successful_enrichments': result['successful_enrichments'],
                        'success_rate': result['success_rate'],
                        'processing_time': manufacturer_processing_time,
                        'output_file': result['output_file'],
                        'status': 'COMPLETED'
                    })
                    
                    print(f"✅ {manufacturer} processing completed successfully!")
                    print(f"📄 Output file: {result['output_file']}")
                    print(f"📊 Processed: {result['total_processed']:,} records")
                    print(f"✅ Successful: {result['successful_enrichments']:,} enrichments")
                    print(f"📈 Success rate: {result['success_rate']:.1f}%")
                    print(f"⏱️ Time: {manufacturer_processing_time/60:.1f} minutes")
                    
                else:
                    print(f"❌ {manufacturer} processing failed or was cancelled")
                    self.overall_stats['manufacturer_results'].append({
                        'manufacturer': manufacturer,
                        'total_records': total_records_for_manuf,
                        'processed_records': 0,
                        'successful_enrichments': 0,
                        'processing_time': manufacturer_processing_time,
                        'output_file': None,
                        'status': 'FAILED'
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
                logger.error(f"Error processing manufacturer {manufacturer}: {e}")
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
        print(f"   🎯 Total successful enrichments: {self.overall_stats['total_successful_enrichments']:,}")
        
        if self.overall_stats['total_records_processed'] > 0:
            overall_success_rate = (self.overall_stats['total_successful_enrichments'] / 
                                  self.overall_stats['total_records_processed']) * 100
            print(f"   📈 Overall success rate: {overall_success_rate:.1f}%")
        
        print(f"   ⏱️ Total processing time: {total_time/60:.1f} minutes")
        print(f"   🔧 Total API calls: {self.total_api_calls}")
        print(f"   ✅ Successful API calls: {self.successful_calls}")
        
        print(f"\n📋 MANUFACTURER-BY-MANUFACTURER RESULTS:")
        print(f"{'Manufacturer':<15} {'Status':<10} {'Records':<8} {'Success':<8} {'Rate':<6} {'Time':<8} {'Output File'}")
        print("-" * 100)
        
        for result in self.overall_stats['manufacturer_results']:
            status = result['status']
            records = f"{result['processed_records']:,}"
            success = f"{result['successful_enrichments']:,}"
            rate = f"{result.get('success_rate', 0):.1f}%" if result['processed_records'] > 0 else "N/A"
            time_str = f"{result['processing_time']/60:.1f}m"
            output = result.get('output_file', 'N/A')[:30] + "..." if result.get('output_file') and len(result.get('output_file', '')) > 30 else result.get('output_file', 'N/A')
            
            print(f"{result['manufacturer']:<15} {status:<10} {records:<8} {success:<8} {rate:<6} {time_str:<8} {output}")
        
        print(f"\n🎯 All output files are saved in the current directory")
        print(f"📝 Check manufacturer_enrichment.log for detailed processing logs")
        print("="*100)

# ─────────────────────────────── UPDATED MAIN FUNCTION ────────────────────────────────

def main():
    """Updated main function for multi-manufacturer processing"""
    load_dotenv()
    API_KEY = os.getenv("OPENAI_API_KEY")
    INPUT_FILE = "COTs Data Cleanup - 2025 R1.xlsx"
    
    # 🔧 CONFIGURE YOUR MANUFACTURERS ARRAY HERE
    MANUFACTURERS_ARRAY = [
          "GÉNÉRIQUE",
    "TIMKEN FAFNIR",
    "SCHNEIDER ELECTRIC",
    "PHOENIX CONTACT",
    "SCHMALZ",
    "BAUER",
    "EMERSON",
    "WALDES TRUARC",
    "AUSTIN ENCLOSURES",
    "MORSE"

    ]
    
    # 🔧 OPTIONAL: Set maximum records per manufacturer (None for all records)
    MAX_RECORDS_PER_MANUFACTURER = None  # Set to None to process all records
    
    if not API_KEY:
        API_KEY = input("Enter OPENAI_API_KEY: ").strip() or exit()

    if not os.path.exists(INPUT_FILE):
        print(f"ERROR: {INPUT_FILE} not found")
        return

    # Create enricher (no need to pass manufacturers to constructor anymore)
    enricher = BatchProcessingEnricher(API_KEY)

    print(f"\n=== MULTI-MANUFACTURER BATCH PROCESSING CONFIGURATION ===")
    print(f"INPUT_FILE: {INPUT_FILE}")
    print(f"MANUFACTURERS: {MANUFACTURERS_ARRAY}")
    print(f"MAX_RECORDS_PER_MANUFACTURER: {MAX_RECORDS_PER_MANUFACTURER or 'ALL'}")
    print(f"BATCH_SIZE: {BATCH_SIZE} (records per API call)")
    print(f"CHUNK_SIZE: {CHUNK_SIZE} (records per chunk)")
    print(f"Features:")
    print(f"  🔄 Automatic manufacturer progression")
    print(f"  📊 Dynamic record count calculation")
    print(f"  📝 Individual output files per manufacturer")
    print(f"  📈 Comprehensive progress tracking")
    print(f"  ⚡ OpenAI batch processing")
    print(f"  ⏱️ Configurable API rate limiting ({API_CALL_DELAY_SECONDS}s delay)") 
    
    # Confirm before starting
    if input(f"\n🚀 Start multi-manufacturer processing for {len(MANUFACTURERS_ARRAY)} manufacturers? (y/N): ").lower() != "y":
        return

    # Process all manufacturers
    final_results = enricher.process_multiple_manufacturers(
        manufacturers_array=MANUFACTURERS_ARRAY,
        input_file=INPUT_FILE,
        max_records_per_manufacturer=MAX_RECORDS_PER_MANUFACTURER
    )
    
    if final_results:
        print(f"\n🎉 Multi-manufacturer processing completed!")
        print(f"📊 Check the summary above for detailed results")
    else:
        print("❌ Multi-manufacturer processing failed")

if __name__ == "__main__":
    try:
        import openpyxl  # noqa: F401
    except ImportError:
        print("pip install pandas requests openpyxl python-dotenv")
        exit(1)
    main()
