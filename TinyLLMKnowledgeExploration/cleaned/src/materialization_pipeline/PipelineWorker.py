import os
import json
from multiprocessing import Process
from typing import Callable, Any
from dataclasses import asdict
from EntityState import EntityState
from typing import List
import pandas as pd
import duckdb
import numpy as np

class PipelineWorker(Process):
    def __init__(
        self, 
        worker_id: int,
        stage_name: str,
        step_name: str, 
        input_queue: Any, 
        output_queues: Any, 
        model_name: str | None = None,
        use_spacy: bool = False,
        use_vllm: bool = False,
        api_key: str | None = None,
        gpu_id: str | None = None,
        cpus_per_worker: int = 1,
        batch_size: int = 1,          
        timeout_seconds: float = 0.1,
        output_dir: str | None = None,
        scratch_dir: str | None = None,
        in_flight_counter: int = None,
        db: str | None = None,
        max_db_size_gb: int | None = None,
        subcrawlTopic: str | None = None
    ):
        super().__init__()
        self.worker_id = worker_id
        self.stage_name = stage_name
        self.step_name = step_name
        self.input_queue = input_queue
        self.output_queues = output_queues
        self.model_name = model_name
        self.use_spacy = use_spacy
        self.api_key = api_key
        self.use_vllm = use_vllm
        self.gpu_id = gpu_id
        self.cpus_per_worker = cpus_per_worker
        self.batch_size = batch_size
        self.timeout_seconds = timeout_seconds
        self.output_dir = output_dir
        self.scratch_dir = scratch_dir
        self.in_flight_counter = in_flight_counter
        self.db = db
        self.max_db_size_gb = max_db_size_gb
        self.subcrawlTopic = subcrawlTopic  
        
        self.model = None
        self.tokenizer = None
        self.conn = None
        self.client = None
        self.nlp = None

    def _prepare_resources(self):
        """
        Universal initialization loop executed strictly inside the child process.
        """
        self._set_determinism(seed=42, strict=not self.use_vllm)
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        if self.output_dir:
            os.makedirs(self.output_dir, exist_ok=True)

        if self.cpus_per_worker:
            cpus_str = str(self.cpus_per_worker)
            os.environ["OMP_NUM_THREADS"] = cpus_str
            os.environ["MKL_NUM_THREADS"] = cpus_str
            os.environ["OPENBLAS_NUM_THREADS"] = cpus_str
            os.environ["VECLIB_MAXIMUM_THREADS"] = cpus_str
            os.environ["NUMEXPR_NUM_THREADS"] = cpus_str
            
            try:
                import torch
                torch.set_num_threads(self.cpus_per_worker)
            except ImportError:
                pass

        if self.gpu_id is not None:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(self.gpu_id)

        if self.model_name and not self.api_key and not self.use_spacy:
            if self.use_vllm:
                from vllm import LLM
                from vllm.config import AttentionConfig
                from vllm.v1.attention.backends.registry import AttentionBackendEnum
                
                os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn" 
                os.environ["VLLM_BATCH_INVARIANT"] = "1"  

                print(f"[{self.stage_name}-Worker {self.worker_id}] Loading {self.model_name} with vLLM on GPU: {self.gpu_id}...")
                
                visible_gpus = [
                    g.strip()
                    for g in str(self.gpu_id).split(",")
                    if g.strip()
                ] if self.gpu_id is not None else []

                tensor_parallel_size = max(1, len(visible_gpus))

                self.model = LLM(
                    model=self.model_name,
                    dtype="bfloat16",
                    tensor_parallel_size=tensor_parallel_size,
                    gpu_memory_utilization=0.8,
                    seed=42,
                    enforce_eager=True,
                    attention_config=AttentionConfig(backend=AttentionBackendEnum.FLASH_ATTN),
                    #enable_prefix_caching=False
                )
                
                print(f"[{self.stage_name}-Worker {self.worker_id}] vLLM model loaded.")
            else:
                import torch
                from transformers import AutoTokenizer, AutoModelForCausalLM

                print(f"[{self.stage_name}-Worker {self.worker_id}] Loading {self.model_name} on GPU(s): {self.gpu_id}...")
                
                self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
                self.tokenizer.padding_side = "left"
                
                if self.gpu_id is not None and torch.cuda.is_available():
                    self.model = AutoModelForCausalLM.from_pretrained(
                        self.model_name,
                        torch_dtype=torch.bfloat16, 
                        device_map="auto",
                        attn_implementation="eager",          
                    )
                    #self.model = AutoModelForCausalLM.from_pretrained(
                    #    self.model_name,
                    #    torch_dtype=torch.bfloat16,         
                    #).to("cuda") #forcing the model onto the GPU now
                    print(f"[{self.stage_name}-Worker {self.worker_id}] GPU detected and assigned.")
                    print(f"[{self.stage_name}-Worker {self.worker_id}] Model device: {next(self.model.parameters()).device}")
                    print(f"[{self.stage_name}-Worker {self.worker_id}] CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES', 'not set')}")
                    print(f"[{self.stage_name}-Worker {self.worker_id}] Visible GPU count: {torch.cuda.device_count()}")
                    print(f"[{self.stage_name}-Worker {self.worker_id}] Model device: {next(self.model.parameters()).device}")
                else:
                    # CPU fallback configuration
                    print(f"[{self.stage_name}-Worker {self.worker_id}] No GPU detected or assigned. Loading {self.model_name} on CPU...")
                    self.model = AutoModelForCausalLM.from_pretrained(
                        self.model_name,
                        attn_implementation="eager",
                    )
                self.model.eval()

        if self.api_key:
            from openai import OpenAI
            self.client = OpenAI(base_url="https://llm.scads.ai/v1",api_key=self.api_key)
        
        if self.use_spacy:
            import spacy
            self.nlp = spacy.load(self.model_name)

        if self.db:
            # Optional sanity cleanup
            if os.path.exists(self.db):
                os.remove(self.db)

            # Remove WAL too if present
            wal_path = f"{self.db}.wal"
            if os.path.exists(wal_path):
                os.remove(wal_path)

            config = {}

            if self.max_db_size_gb:
                config["memory_limit"] = f"{self.max_db_size_gb}GB"

            self.conn = duckdb.connect(
                self.db,
                config=config
            )

            cursor = self.conn.cursor()
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS entities (
                    query_entity VARCHAR PRIMARY KEY,
                    depth INTEGER,
                    facts TEXT,
                    children TEXT,
                    parent_entity VARCHAR
                );
            """)
            self.conn.commit()

            print(
                f"[{self.stage_name}-Worker {self.worker_id}] "
                f"Initialized DuckDB: {self.db}"
            )

    def run(self):
        self._prepare_resources()
        import queue
        import time
        from Registry import PROCESSING_REGISTRY
        import ProcessingStepCollection
        import sys

        processing_step_func = PROCESSING_REGISTRY.get(self.step_name)
        print(f"[{self.stage_name}-Worker {self.worker_id}] Resources ready, entering processing loop")
        sys.stdout.flush()
        entity_buffer: List[EntityState] = []
        batch_idx = 0  # To give unique tracking IDs to downstream files

        while True:
            start_time = time.time()
            poison_pill_received = False

            while len(entity_buffer) < self.batch_size:
                time_left = self.timeout_seconds - (time.time() - start_time)
                
                #if len(entity_buffer) > 0 and time_left <= 0:
                if time_left <= 0: #I suppose we can also break if we have no entities and we are out of time, since then we will just loop back and wait for the next entity, this way we avoid unnecessary latency in the case of a slow stream of entities
                    break 

                try:
                    file_path = self.input_queue.get(
                        block=True, 
                        timeout=None if not entity_buffer else max(0.001, time_left)
                    )
                    
                    if file_path is None: 
                        poison_pill_received = True
                        self.input_queue.put(None) #safety
                        break
                        
                    new_entities = self.load_batch_from_parquet(file_path)
                    entity_buffer.extend(new_entities)

                except queue.Empty:
                    break  

            if entity_buffer:
                current_batch = entity_buffer[:self.batch_size]
                entity_buffer = entity_buffer[self.batch_size:]  # Keep the remainder for next time

                try:
                    t0 = time.perf_counter()
                    results = processing_step_func(current_batch, worker=self)
                    elapsed = time.perf_counter() - t0
                    per_entity = elapsed / len(current_batch) if current_batch else 0
                    print(f"[{self.stage_name}-Worker {self.worker_id}] Processed {len(current_batch)} entities → {len(results) if results else 0} results | batch={elapsed:.3f}s  per_entity={per_entity:.3f}s")
                    sys.stdout.flush()
                    #for r in (results or []):
                    #    print(f"  → {r.query_entity} (depth={r.depth}, facts_len={len(r.facts)}, triples={len(r.triples)})")
                    if results:
                        num_queues = len(self.output_queues) if self.output_queues else 0
                        total_items_queued = len(results) * num_queues

                        with self.in_flight_counter.get_lock():
                            self.in_flight_counter.value += total_items_queued
                            self.in_flight_counter.value -= len(current_batch)

                        if self.output_queues:
                            #stage_dir = self.output_dir if self.output_dir else "scratch/stage"
                            
                            for q_idx, output_queue in enumerate(self.output_queues):
                                # Incorporate the queue index (q_idx) into the file name to guarantee uniqueness
                                saved_file_path = self.save_batch_to_parquet(
                                    batch=results,
                                    stage_dir=self.scratch_dir,
                                    worker_id=self.worker_id,
                                    batch_idx=batch_idx,
                                    queue_idx=q_idx  
                                )
                                
                                # Put the UNIQUE path into this specific queue
                                output_queue.put(saved_file_path)
                                
                            batch_idx += 1

                        if self.output_dir:
                            with open(os.path.join(self.output_dir, f"worker_{self.worker_id}_output.jsonl"), "a") as f:
                                for result in results:
                                    f.write(json.dumps(asdict(result)) + "\n")
                    else:
                        with self.in_flight_counter.get_lock():
                            self.in_flight_counter.value -= len(current_batch)

                except Exception as e:
                    import traceback
                    traceback.print_exc()
                    print(f"CRITICAL ERROR in [{self.stage_name}-Worker {self.worker_id}]: {e}")
                    with self.in_flight_counter.get_lock():
                        self.in_flight_counter.value -= len(current_batch)
                    sys.stdout.flush()
                    sys.stderr.flush()
                    os._exit(1)
                    break

            if poison_pill_received:
                # Forward the poison pill down the pipeline before shutting down
                if self.output_queues:
                    for output_queue in self.output_queues:
                        output_queue.put(None)
                break
        
        if self.conn:
            self.conn.close()

    def save_batch_to_parquet(self, batch: List[EntityState], stage_dir: str, worker_id: int, batch_idx: int, queue_idx: int) -> str:
        dict_batch = [asdict(e) for e in batch]
        df = pd.DataFrame(dict_batch)
        
        tmp_path = os.path.join(stage_dir, f".tmp_w{worker_id}_b{batch_idx}_q{queue_idx}.parquet")
        final_path = os.path.join(stage_dir, f"w{worker_id}_b{batch_idx}_q{queue_idx}.parquet")
        
        os.makedirs(stage_dir, exist_ok=True)
        
        df.to_parquet(tmp_path, engine="pyarrow", index=False)
        
        os.rename(tmp_path, final_path)
        
        return final_path #note we then put the paths into the output queue and then the next worker can read them and then delete them after reading, this way we avoid any issues with multiple workers writing to the same file and also we have a clear handoff between workers

    def load_batch_from_parquet(self, file_path: str) -> List[EntityState]:
        df = pd.read_parquet(file_path, engine="pyarrow")
        
        batch = []
        for row in df.to_dict(orient="records"):
            # Ensure sequence fields are native Python lists, not numpy arrays
            for list_field in ["children"]:  
                if list_field in row and row[list_field] is not None:
                    if isinstance(row[list_field], np.ndarray):
                        row[list_field] = row[list_field].tolist()
                    elif not isinstance(row[list_field], list):
                        row[list_field] = list(row[list_field])
                else:
                    row[list_field] = []
            #NOTE: if I ever add another list field, we have to use the same procudure
            #The issue is that processing steps expect native Python lists, but when we save to parquet and load back, they might come back as numpy arrays or other types, so we need to ensure that they are converted back to lists before we create the EntityState objects
            for list_field in ["triples"]:  
                if list_field in row and row[list_field] is not None:
                    if isinstance(row[list_field], np.ndarray):
                        row[list_field] = row[list_field].tolist()
                    elif not isinstance(row[list_field], list):
                        row[list_field] = list(row[list_field])
                else:
                    row[list_field] = []
            
            for list_field in ["sentences"]:  
                if list_field in row and row[list_field] is not None:
                    if isinstance(row[list_field], np.ndarray):
                        row[list_field] = row[list_field].tolist()
                    elif not isinstance(row[list_field], list):
                        row[list_field] = list(row[list_field])
                else:
                    row[list_field] = []

            for list_field in ["child_contexts"]:  
                if list_field in row and row[list_field] is not None:
                    if isinstance(row[list_field], np.ndarray):
                        row[list_field] = row[list_field].tolist()
                    elif not isinstance(row[list_field], list):
                        row[list_field] = list(row[list_field])
                else:
                    row[list_field] = []
            # Ensure metadata is handled if it loaded back as a non-dict type or None
            if "metadata" in row and (row["metadata"] is None or not isinstance(row["metadata"], dict)):
                row["metadata"] = {"initialized": True}
                
            batch.append(EntityState(**row))
        
        try:
            os.remove(file_path)
        except FileNotFoundError:
            pass
            
        return batch
    
    def _set_determinism(self, seed: int = 42, strict: bool = True):
        import os, random, numpy as np, torch
        os.environ["PYTHONHASHSEED"] = str(seed)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

        if strict:
            torch.use_deterministic_algorithms(True)
            torch.backends.cudnn.benchmark = False
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False