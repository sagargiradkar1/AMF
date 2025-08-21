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


# ───────────────────────────── BATCH PROCESSING ENRICHER ────────────────────────────────


class BatchProcessingEnricher:
    def __init__(self, api_key: str, manufacturers: List[str]):
        self.api_key = api_key
        self.manufacturers = [m.upper().strip() for m in manufacturers]
        self.base_url = "https://api.openai.com/v1/chat/completions"  # Changed to OpenAI
        self.session = requests.Session()
        self.total_api_calls = 0
        self.successful_calls = 0
        self.batch_calls = 0
        self.individual_calls = 0
        
        # Sequential processing control
        self.current_batch = 0
        self.batch_lock = threading.Condition()
        self.master_df = pd.DataFrame()
        
        # Manufacturer-specific website preferences
        self.manufacturer_websites = {
            "ALLEN-BRADLEY": ["rockwellautomation.com", "ab.com"],
            "SMC": ["smcworld.com", "smcpneumatics.com", "smc.com"],
            "FESTO": ["festo.com", "festo.de"],
            "IGUS": ["igus.com", "igus.de"],
            "PARKER": ["parker.com"],
            "BOSCH": ["bosch.com", "boschrexroth.com"],
            "SIEMENS": ["siemens.com"],
            "ABB": ["abb.com"],
            "SCHNEIDER": ["schneider-electric.com"]
        }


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
        
        # Enhanced batch prompt with clearer structure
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
        print(f"   entire prompt : {prompt} ")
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
        """Updated method to call OpenAI API"""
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
        print(f"🔍 Body ::{body}")
        self.total_api_calls += 1
        print(f"🌐 Making OpenAI API call #{self.total_api_calls}...")
        
        for attempt in range(retries):
            try:
                r = self.session.post(self.base_url, headers=headers,
                                    json=body, timeout=60)  # Increased timeout for OpenAI
                if r.status_code == 429:
                    logger.warning("Rate-limited, sleeping 60 s …")
                    print("⏳ Rate limited, waiting 60 seconds...")
                    time.sleep(60)
                    continue
                r.raise_for_status()
                self.successful_calls += 1
                response_data = r.json()
                content = response_data["choices"][0]["message"]["content"]
                print(f"✅ OpenAI API call successful, response length: {len(content)} chars")
                return {"success": True, "content": content}
            except requests.exceptions.RequestException as e:
                logger.warning("API attempt %s/%s failed: %s",
                             attempt + 1, retries, e)
                print(f"❌ API attempt {attempt + 1}/{retries} failed: {e}")
                time.sleep(2 ** attempt)
        
        print("❌ All API retries failed")
        return {"success": False, "error": "All retries failed", "content": ""}


    def parse_batch_response_enhanced(self, txt: str, expected_records: int) -> List[Dict[str, str]]:
        """Enhanced batch parsing with multiple strategies for better accuracy"""
        results = []
        
        print(f"🔍 Parsing batch response for {expected_records} records...")
        print(f"📄 Response length: {len(txt)} characters")
        
        # Log first 500 characters for debugging
        logger.debug(f"Response preview: {txt[:500]}...")
        
        # Strategy 1: Parse using enhanced separators
        record_sections = re.split(r'===\s*RECORD\s+(\d+)\s+RESULTS\s*===', txt, flags=re.IGNORECASE)
        
        print(f"🔄 Strategy 1: Found {len(record_sections)} sections using enhanced separators")
        
        if len(record_sections) >= 3:  # We expect at least 3 sections for 1 record
            for i in range(1, len(record_sections), 2):
                if i + 1 < len(record_sections):
                    record_number = record_sections[i]
                    record_content = record_sections[i + 1]
                    
                    # Remove the closing separator
                    record_content = re.sub(r'={20,}.*?$', '', record_content, flags=re.MULTILINE).strip()
                    
                    print(f"   📋 Parsing record {record_number}")
                    record_data = self.parse_single_record(record_content)
                    results.append(record_data)
                    
                    # Log what was extracted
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
            
            # Extract all occurrences of each field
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
        
        # Ensure we have the right number of results
        while len(results) < expected_records:
            print(f"⚠️ Adding empty record {len(results) + 1}")
            results.append({k: "" for k in ["manufacturer", "item_id", "item_name", "website", "validation"]})
        
        # Report final results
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
        
        # Remove common "not found" indicators
        if value.upper() in ["NOT_FOUND", "NOT FOUND", "N/A", "NONE", "UNKNOWN", ""]:
            return ""
        
        return value


    def quality_score(self, original: dict, enriched: dict) -> int:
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
            df.at[idx, "Found Item Id using OpenAI"] = enriched["item_id"]  # Updated column name
            print(f"      ✅ Item ID: {enriched['item_id']}")
        
        if enriched["website"]:
            df.at[idx, "Search_URL"] = enriched["website"]
            print(f"      ✅ Website: {enriched['website'][:50]}...")


        qscore = self.quality_score(original, enriched)
        
        df.at[idx, "Validated"] = (
            "YES" if enriched["validation"].upper() == "CONFIRMED" else "Sagar"
        )
        
        # Quality scoring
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
        
        # Wait for turn
        self.wait_for_batch_turn(batch_id)
        
        print(f"\n📦 PROCESSING BATCH {batch_id}")
        print(f"   Records: {len(chunk_df)}")
        if len(chunk_df) > 0:
            print(f"   Index range: {chunk_df.index[0]} to {chunk_df.index[-1]}")
        
        start_time = time.time()
        
        try:
            # Process chunk using batch method
            success_count = self.process_chunk_with_batches(chunk_df)
            
            processing_time = time.time() - start_time
            success_rate = (success_count / len(chunk_df)) * 100
            
            # Write to file
            self.append_to_master_file(chunk_df, output_file, batch_id)
            
            print(f"   ⏱️ Processing time: {processing_time:.1f} seconds")
            print(f"   📈 Success rate: {success_rate:.1f}% ({success_count}/{len(chunk_df)})")
            print(f"   💾 Written to: {output_file}")
            
            # Mark as complete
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
        
        # Process in batches
        for i in range(0, len(indices_to_process), BATCH_SIZE):
            batch_indices = indices_to_process[i:i + BATCH_SIZE]
            batch_num = (i // BATCH_SIZE) + 1
            
            print(f"\n   📊 API Batch {batch_num}: Processing {len(batch_indices)} records")
            
            # Create batch of rows
            rows = [df.loc[idx].to_dict() for idx in batch_indices]
            
            # Create batch prompt
            prompt, level = self.create_batch_query(rows)
            
            # Call OpenAI API
            result = self.call_openai_api(prompt, self.get_api_parameters(level))
            
            if result["success"]:
                # Parse batch response
                batch_results = self.parse_batch_response_enhanced(result["content"], len(batch_indices))
                print(f"   📈 result :: {batch_results}")
                # Apply results to dataframe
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
            
            # Rate limiting - OpenAI has different rate limits
            time.sleep(1)  # Reduced from 2 seconds as OpenAI typically has higher rate limits
        
        return success_count


    def append_to_master_file(self, chunk_df: pd.DataFrame, output_file: str, batch_id: int):
        """Append processed chunk to master file"""
        
        # Define column order (updated with OpenAI column)
        order = [
            "Unnamed: 0", "Object ID", "Object Name",
            "Manufacturer Item Id", "Manufacturer Item Id Verified",
            "Manufacturer Item Name", "Text", "Classification",
            "Proposed\nManuf Item Id", "Proposed\nManuf Item Id Verified",
            "Proposed\nManuf Name", "Validated", "Note", "Object Status",
            "Supplier Number", "Supplier Name", "Data Quality",
            "Use For Research", "Source Data",
            "Found Item Id using OpenAI", "Search_URL"  # Updated column name
        ]
        
        # Ensure all columns exist
        for col in order:
            if col not in chunk_df.columns:
                chunk_df[col] = ""
        
        chunk_df = chunk_df[order]
        
        # Write to file
        if batch_id == 0:
            # First batch - create new file
            chunk_df.to_excel(output_file, index=False, engine="openpyxl")
            self.master_df = chunk_df.copy()
            print(f"   📄 Created new file: {output_file}")
        else:
            # Subsequent batches - append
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
        
        if input(f"\n🚀 Start OpenAI batch prompt processing of {total_chunks} chunks? (y/N): ").lower() != "y":
            return None
        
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
            
            # Create thread for this chunk
            def process_wrapper(batch_id=i, chunk=chunk_df):
                result = self.process_batch_chunk(batch_id, chunk, output_file)
                batch_results.append(result)
            
            thread = threading.Thread(target=process_wrapper)
            threads.append(thread)
            thread.start()
        
        # Wait for all threads
        for thread in threads:
            thread.join()
        
        # Final statistics
        total_success = sum(r['success_count'] for r in batch_results if r['success'])
        total_processed = sum(r['total_records'] for r in batch_results)
        total_time = sum(r['processing_time'] for r in batch_results)
        final_success_rate = (total_success / total_processed * 100) if total_processed > 0 else 0
        
        print(f"\n🎉 OPENAI BATCH PROMPT PROCESSING COMPLETED!")
        print(f"📊 Total records processed: {total_processed:,}")
        print(f"✅ Successfully enriched: {total_success:,}")
        print(f"📈 Overall success rate: {final_success_rate:.1f}%")
        print(f"⏱️ Total processing time: {total_time/60:.1f} minutes")
        print(f"🔧 API calls: {self.batch_calls} batch calls, {self.successful_calls} total successful")
        print(f"💾 Final file: {output_file}")
        
        return output_file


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


    def filter_manufacturers(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, str]:
        """Filter dataframe for specified manufacturers"""
        manuf_column = None
        
        candidate_cols = [
            c for c in df.columns
            if "manufacturer" in str(c).replace("\n", " ").lower()
            and "name" in str(c).replace("\n", " ").lower()
        ]
        
        if not candidate_cols:
            raise ValueError("No column containing both 'manufacturer' and 'name' found.")
        
        manuf_column = candidate_cols[0]
        logger.info(f"Using manufacturer column: {repr(manuf_column)}")
        
        pattern = "|".join(re.escape(m.strip().upper()) for m in self.manufacturers)
        
        mask = (
            df[manuf_column]
            .astype(str)
            .str.replace(r"\s+", " ", regex=True)
            .str.strip()
            .str.upper()
            .str.contains(pattern, na=False)
        )
        
        filtered_df = df[mask]
        logger.info(f"Filtered records for manufacturers {self.manufacturers}: {len(filtered_df)}")
        
        return filtered_df, manuf_column


# ─────────────────────────────── MAIN FUNCTION ────────────────────────────


def main():
    load_dotenv()
    API_KEY = os.getenv("OPENAI_API_KEY")  # Changed environment variable
    INPUT_FILE = "COTs Data Cleanup - 2025 R1.xlsx"
    
    MANUFACTURERS = ["ALLEN-BRADLEY"]
    MAX_RECORDS = 600  # For testing


    if not API_KEY:
        API_KEY = input("Enter OPENAI_API_KEY: ").strip() or exit()


    if not os.path.exists(INPUT_FILE):
        print(f"ERROR: {INPUT_FILE} not found")
        return


    enricher = BatchProcessingEnricher(API_KEY, MANUFACTURERS)
    df = enricher.load_and_validate_excel(INPUT_FILE)


    if df is None:
        return


    # Filter for SMC manufacturers
    work_df, manuf_column = enricher.filter_manufacturers(df)
    work_df = work_df.head(MAX_RECORDS).copy()


    print(f"\n=== OPENAI BATCH PROMPT PROCESSING CONFIGURATION ===")
    print(f"BATCH_SIZE: {BATCH_SIZE} (records per API call)")
    print(f"CHUNK_SIZE: {CHUNK_SIZE} (records per chunk)")
    print(f"MAX_RECORDS: {MAX_RECORDS} (for testing)")
    print(f"Processing Mode: OPENAI BATCH PROMPTS")
    print(f"Features:")
    print(f"  🔄 Uses create_batch_query method")
    print(f"  📦 Multiple records per API call")
    print(f"  🔍 Enhanced batch response parsing")
    print(f"  📝 Sequential sheet updates")
    print(f"\nFiltered records: {len(work_df):,}")
    
    if work_df.empty:
        print("No records found for processing")
        return


    # Process using batch prompts
    final_file = enricher.process_with_batch_prompts(work_df)
    
    if final_file:
        print(f"\n🎉 OpenAI batch prompt processing completed successfully!")
        print(f"📄 Final file: {final_file}")
    else:
        print("Processing was cancelled or failed")


if __name__ == "__main__":
    try:
        import openpyxl  # noqa: F401
    except ImportError:
        print("pip install pandas requests openpyxl python-dotenv")
        exit(1)
    main()
