import yaml
import argparse
from Pipeline import Pipeline
from PipelineStage import PipelineStage
from EntityState import EntityState
from multiprocessing import Queue
from Registry import PROCESSING_REGISTRY
import os
import shutil
import pandas as pd
from dataclasses import asdict
import multiprocessing as mp

#This script exsists to take in a yaml config file as input and build 
#a corresponding pipeline out of it
#here also access to a list is needed containing a mapping from processing steps to names

#This is also the entry script for each pipeline, therefore
#this will be called by a batch script

parser = parser = argparse.ArgumentParser(description="Add a config file")
parser.add_argument("--config_path", type=str, default="basicConfig.yaml", help="Path to the pipeline config file")

def load_pipeline_config(config_path):
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config

def build_pipeline_from_config(config):
    pipeline = Pipeline(config)

    if os.path.exists(pipeline.scratch_dir):
        print(f"[Pipeline] Found old scratch directory from previous run. Cleaning up {pipeline.scratch_dir}...")
        shutil.rmtree(pipeline.scratch_dir)
        
    # Re-create the clean master scratch folder
    os.makedirs(pipeline.scratch_dir, exist_ok=True)

    key = os.getenv("API_KEY")
    if key:
        pipeline.api_key = key
    '''api_path = config.get("api_key_path")
    if api_path:
        api_path = os.path.expanduser(api_path)
        if os.path.isfile(api_path):
            try:
                with open(api_path, "r") as f:
                    api_key = f.read().strip()
                    pipeline.api_key = api_key
            except Exception as e:
                print(f"[Pipeline] Warning: failed to read api_key_path '{api_path}': {e}")
            else:
                print(f"[Pipeline] Info: api_key_path '{api_path}' not found, skipping.")
    else:
        print(f"[Pipeline] Info: No api_key_path specified in config, skipping API key loading.")'''

    node_mapping = {}
    seed_word = config['pipeline'].get('seed_entity', 'Babylon')
    for node_name, node_info in config['pipeline']['nodes'].items():
        num_workers = node_info.get('workers', 1)
        output_dir = node_info.get('output_dir', None)
        scratch_dir = node_info.get('scratch_dir', node_name) #if no scratch dir is specified for the node, use a subfolder of the pipelines scratch dir with the same name as the node
        #I had to do this because I cannot pass the actual processing step function to the stage because of multiprocessing pickling issues, therefore I need to set the step name and then have the worker look up the function in the registry
        stage = PipelineStage(
            name=node_name, 
            processing_step=node_name, 
            workers=num_workers, 
            resources=node_info.get('resources', {}), 
            model_name=node_info.get('model_name', None), 
            api_key=pipeline.api_key if node_info.get('use_api', False) else None,
            use_spacy=node_info.get('is_spacy_model', False),
            use_vllm=node_info.get('use_vllm', False),
            output_dir=None,
            db=node_info.get('db', None),
            max_db_size_gb=node_info.get('max_db_size_gb', None),
            subcrawlTopic=seed_word
        )
        pipeline.add_stage(stage, stage_output_dir=output_dir, stage_scratch_dir=scratch_dir)
        node_mapping[node_name] = stage
        stage.resources = node_info.get('resources', {})
    
    for edge in config['pipeline']['edges']:
        from_node = edge['from']
        to_node = edge['to']
        
        from_stage = node_mapping[from_node]
        to_stage = node_mapping[to_node]
        
        queue = Queue()

        from_stage.add_output_queue(queue)
        to_stage.set_input_queue(queue)
    
    return pipeline

'''if __name__ == "__main__":

    config = load_pipeline_config(parser.parse_args().config_path)
    
    pipeline = build_pipeline_from_config(config)
    
    seed_word = config['pipeline'].get('seed_entity', 'Babylon')
    initial_seed = EntityState(
        query_entity=seed_word,
        depth=0,
        facts="",
        children=[],
        parent_entity=""
    )

    pipeline.start(initial_seed)'''

if __name__ == "__main__":
    try:
        mp.set_start_method('spawn', force=True)
        print("[Pipeline] Multiprocessing start method set to 'spawn'.")
    except RuntimeError:
        print("[Pipeline] Warning: Multiprocessing start method already set.")

    config = load_pipeline_config(parser.parse_args().config_path)
    pipeline = build_pipeline_from_config(config)
    
    seed_word = config['pipeline'].get('seed_entity', 'Babylon')
    initial_seed = EntityState(
        query_entity=seed_word,
        depth=0,
        facts="",
        children=[],
        parent_entity="",
        metadata={"initialized": True},
        triples=[]
    )

    first_stage = pipeline.stages[0]
    
    bootstrap_df = pd.DataFrame([asdict(initial_seed)])
    bootstrap_path = os.path.join(first_stage.scratch_dir, "bootstrap_seed.parquet")
    bootstrap_df.to_parquet(bootstrap_path, engine="pyarrow", index=False)

    pipeline.start(bootstrap_path)