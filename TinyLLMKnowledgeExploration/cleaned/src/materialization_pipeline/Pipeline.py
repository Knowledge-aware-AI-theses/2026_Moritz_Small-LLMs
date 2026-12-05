from PipelineStage import PipelineStage
from PipelineWorker import PipelineWorker
from EntityState import EntityState
from multiprocessing import Queue, Value
import os
import time
from openai import OpenAI
#here a pipeline will be defined which is then build form a yaml config file

#this thing needs an output directory (which each pipeline stage should have)

#each stage in the pipeline has a bunch of workers
#each worker reads from a synchonized queue and does a processing step
#after thats the worker writes the result to the queue of the next stage and
#if specified to a file as well for the sake of debugging and analysis

class Pipeline:
    def __init__(self, config):
        self.config = config
        self.stages = []
        #self.output_dir = config.get("output_dir", "output")
        #self.scratch_dir = config.get("scratch_dir", "scratch")
        pipeline_config = config.get("pipeline", {})
        self.output_dir = pipeline_config.get("output_dir", "output")
        self.scratch_dir = pipeline_config.get("scratch_dir", "scratch")
        self.in_flight_counter = Value('i', 0)
        self.api_key = None

    def add_stage(self, stage, input_queue=None, output_queues=None, stage_output_dir=None, stage_scratch_dir=None):
        self.stages.append(stage)
        stage.set_input_queue(input_queue)
        for output_queue in (output_queues or []):
            stage.add_output_queue(output_queue)
        if stage_output_dir is not None:
            stage.output_dir = os.path.join(self.output_dir, stage_output_dir)
        if stage_scratch_dir is not None:
            stage.scratch_dir = os.path.join(self.scratch_dir, stage_scratch_dir)
            os.makedirs(stage.scratch_dir, exist_ok=True) # ensure the scratch directory for the stage exists
        stage.in_flight_counter = self.in_flight_counter

    def run(self):
        processes = []
        
        slurm_gpus = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        allocated_gpus = [g.strip() for g in slurm_gpus.split(",") if g.strip()] if slurm_gpus else []

        gpu_pointer = 0

        for stage in self.stages:
            gpus_per_worker = stage.resources.get("gpus_per_worker", 0) if stage.resources else 0
            cpus_per_worker = stage.resources.get("cpus_per_worker", 1) if stage.resources else 1
            model_name = getattr(stage, 'model_name', None)

            for worker_id in range(stage.workers):
                gpu_id_str = None
                
                #this should technically also work if we have more workers than allocated gpus, since then we just loop through the allocated gpus and assign them to workers in a round robin way
                if gpus_per_worker > 0:
                    if allocated_gpus:
                        worker_gpus = [
                            allocated_gpus[(gpu_pointer + i) % len(allocated_gpus)] 
                            for i in range(gpus_per_worker)
                        ]
                        gpu_id_str = ",".join(worker_gpus)
                    else:
                        worker_gpus = [str(gpu_pointer + i) for i in range(gpus_per_worker)]
                        gpu_id_str = ",".join(worker_gpus)
                    
                    gpu_pointer += gpus_per_worker

                worker = PipelineWorker(
                    worker_id=worker_id,
                    stage_name=stage.name,
                    step_name=stage.processing_step,
                    input_queue=stage.input_queue,
                    output_queues=stage.output_queues,
                    model_name=model_name,
                    api_key=stage.api_key,
                    use_spacy=stage.use_spacy,
                    use_vllm=stage.use_vllm,
                    gpu_id=gpu_id_str,               
                    cpus_per_worker=cpus_per_worker, 
                    batch_size=stage.resources.get("batch_size", 1),
                    timeout_seconds=stage.resources.get("timeout_seconds", 0.1),
                    output_dir=stage.output_dir,
                    scratch_dir=stage.scratch_dir,
                    in_flight_counter=self.in_flight_counter,
                    db=stage.db if hasattr(stage, 'db') else None,
                    max_db_size_gb=stage.max_db_size_gb if hasattr(stage, 'max_db_size_gb') else None,
                    subcrawlTopic=stage.subcrawlTopic if hasattr(stage, 'subcrawlTopic') else None
                )
                #worker.cancel_join_thread()
                worker.start()
                processes.append(worker)
                
        return processes
    
    # finally a function is needed which starts the pipeline by injecting a seed entity and 
    # also we must track that all processes are done, since if every process blocks we might not terminate
    def start(self, bootstrap_path: str):
        """
        Coordinates the execution lifecycle: launches workers, seeds execution,
        monitors completion, and gracefully shuts down.
        """

        workers = self.run()
        
        first_stage = self.stages[0]
        print(f"[Pipeline] Injecting seed entity into {first_stage.name}...")
        
        with self.in_flight_counter.get_lock():
            self.in_flight_counter.value += 1
            
        first_stage.input_queue.put(bootstrap_path)
        time.sleep(1.0)

        print("[Pipeline] Monitoring data processing flow...")
        while True:
            time.sleep(1.0) 
            with self.in_flight_counter.get_lock():
                current_active = self.in_flight_counter.value
            
            #if current_active <= 0:
            #    print("[Pipeline] Execution complete. No items left in flight.")
            #    break
            if current_active <= 0:
                time.sleep(2.0)  # confirm it's not a transient zero
                with self.in_flight_counter.get_lock():
                    current_active = self.in_flight_counter.value
                if current_active <= 0:
                    print("[Pipeline] Execution complete. No items left in flight.")
                    break

        print("[Pipeline] Initiating graceful worker shutdown...")
        #for stage in self.stages:
        #    for _ in range(stage.workers):
        #        stage.input_queue.put(None)

        # Send pills directly to every stage, don't rely on forwarding chain
        for stage in self.stages:
            for _ in range(stage.workers):
                stage.input_queue.put(None)

        for worker in workers:
            worker.join(timeout=30)  # add a timeout
            if worker.is_alive():
                print(f"[Pipeline] Worker {worker.worker_id} did not exit cleanly, terminating.")
                worker.terminate()

        for worker in workers:
            worker.join()
            
        print("[Pipeline] All workers stopped successfully. Pipeline down.")