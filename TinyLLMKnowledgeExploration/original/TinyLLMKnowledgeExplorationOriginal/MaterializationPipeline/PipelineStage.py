from queue import Queue

#This class will be the abstraction of a pipeline stage.
#Therefore it will have a list of workers, an input queue, an output queue
#or in the case that it is the last stage it will need an output directory, such
#that each worker can write its results to a separate file.

class PipelineStage:
    def __init__(
        self,
        name,
        processing_step,
        workers,
        resources,
        model_name=None,
        output_dir=None,
        api_key=None,
        use_spacy=False,
        use_vllm=False,
        db=None,
        max_db_size_gb=None,
        subcrawlTopic=None,
    ):
        self.name = name
        self.processing_step = processing_step
        self.model_name = model_name
        self.api_key = api_key
        self.use_spacy = use_spacy
        self.use_vllm = use_vllm
        self.db = db
        self.max_db_size_gb = max_db_size_gb
        self.subcrawlTopic = subcrawlTopic

        self.workers = workers
        self.resources = resources
        self.output_dir = output_dir #Note: this output dir is a subfolder of the pipelines output_dir

        self.input_queue = None
        self.output_queues = []
    
    def set_input_queue(self, input_queue):
        self.input_queue = input_queue

    def add_output_queue(self, output_queue):
        self.output_queues.append(output_queue)

