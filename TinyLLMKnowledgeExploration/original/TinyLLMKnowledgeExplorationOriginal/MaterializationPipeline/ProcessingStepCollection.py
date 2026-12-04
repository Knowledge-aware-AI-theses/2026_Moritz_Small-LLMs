from Registry import PROCESSING_REGISTRY
from EntityState import EntityState
from PipelineWorker import PipelineWorker
from typing import List
import torch
import re
from transformers import LogitsProcessor
import json
from collections import defaultdict
import sys
from lmformatenforcer import RegexParser
from lmformatenforcer.integrations.transformers import (
    build_transformers_prefix_allowed_tokens_fn
)
import spacy
from vllm import LLM, SamplingParams
from vllm.sampling_params import StructuredOutputsParams
from langdetect import detect, LangDetectException

#Note: the entity state has the following fields:
# query entity, will be set by the fact gen
# depth, will be set by the ne detection
# facts, will be set by the fact gen
# children, will be set by the ner detection 
# parent_entity, will be set by the ner detection
# metadata

@PROCESSING_REGISTRY.register("fact_gen")
def fact_generation_step(entity: List[EntityState], worker: PipelineWorker) -> List[EntityState]:
    model = worker.model
    tokenizer = worker.tokenizer
    #bulletPointPromptPrefix = '''What are facts in the form of bullet points about '''
    # + Entity +
    #bulletPointPromptSuffix = '''?

    #1. ''' 

    bulletPointPromptPrefix = '''What are facts in the form of subject, predicate, object bullet points about '''
    
    bulletPointPromptSuffix = '''?

    1. '''

    prompts = [bulletPointPromptPrefix + e.query_entity + bulletPointPromptSuffix for e in entity]
    responses = usePromptBatch(prompts, model, tokenizer)
    bulletPointList = ['1. ' + bp for bp in responses]
    for e, bp in zip(entity, bulletPointList):
        e.facts = bp

    return entity

@PROCESSING_REGISTRY.register("fact_gen_sents")
def fact_generation_sents_step(entity: List[EntityState], worker: PipelineWorker) -> List[EntityState]:
    model = worker.model
    tokenizer = worker.tokenizer

    prompts = [f'''What are facts in the form of sentences about the topic of "{e.query_entity}"?''' for e in entity]

    responses = usePromptBatch(prompts, model, tokenizer)
    for e, response in zip(entity, responses):
        e.facts = response

    return entity

'''@PROCESSING_REGISTRY.register("light_enforced_fact_gen")
def light_enforced_fact_generation_step(entity: List[EntityState], worker: PipelineWorker) -> List[EntityState]:
    model = worker.model
    tokenizer = worker.tokenizer
    prompts = []
    prefix_fns = []
    for e in entity:
        parser = RegexParser(
            rf"(- {re.escape(e.query_entity)} .*\n?)+"
        )

        prefix_fn = build_transformers_prefix_allowed_tokens_fn(tokenizer, parser)
        
        prompt = f"What are facts in the form of subject, predicate, object bullet points about {e.query_entity}?"
        
        prompts.append(prompt)
        prefix_fns.append(prefix_fn)
    
    results = usePromptBatchWithPrefixFns(
        prompts=prompts,
        prefix_fns=prefix_fns,
        model=model,
        tokenizer=tokenizer
    )
    
    for e, result in zip(entity, results):
        e.facts = result 
        e.sentences = extract_bullet_points_light_enforced(e.facts)

    return entity'''

@PROCESSING_REGISTRY.register("light_enforced_fact_gen")
def light_enforced_fact_generation_step(entity: List[EntityState], worker: PipelineWorker) -> List[EntityState]:
    model = worker.model

    prompts = []
    sampling_params_list = []

    for e in entity:
        #regex_pattern = rf"(- {re.escape(e.query_entity)} [^\n]*\n?)+"
        # Escape special regex characters
        escaped_entity = re.escape(e.query_entity)

        # Replace any '\ ' produced by re.escape with a standard space ' '
        cleaned_entity = escaped_entity.replace(r"\ ", " ")

        # Build the final regex pattern, so that vLLM does not complain
        regex_pattern = rf"(- {cleaned_entity} [^\n]*\n?)+"

        #prompt = f"What are facts in the form of subject, predicate, object bullet points about {e.query_entity}?"
        prompt = f'''What are facts in the form of short, concise bullet points about "{e.query_entity}"?'''
        formatted_prompt = worker.model.get_tokenizer().apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True
        )
        prompts.append(formatted_prompt)

        sampling_params_list.append(
            SamplingParams(
                temperature=0.0,
                seed=42,
                max_tokens=1024,
                structured_outputs=StructuredOutputsParams(regex=regex_pattern),
            )
        )

    outputs = model.generate(prompts, sampling_params_list)

    for e, output in zip(entity, outputs):
        e.facts = output.outputs[0].text.strip()
        e.sentences = extract_bullet_points_light_enforced(e.facts)

    return entity

@PROCESSING_REGISTRY.register("language_filter")
def language_filtering_step(entities: List[EntityState], worker: PipelineWorker) -> List[EntityState]:
    english_entities = []
    
    for e in entities:
        text_to_check = e.facts.strip() if e.facts else ""
        
        if len(text_to_check) < 10:
            # Decide if you want to keep or drop short text. Let's keep it as fallback:
            english_entities.append(e)
            continue
            
        try:
            lang = detect(text_to_check)
            if lang == 'en':
                english_entities.append(e)
            #else:
            #    print(f"[LangFilter] Dropping entity related to '{e.query_entity}' because language detected was '{lang}'")
        except LangDetectException:
            # If detection fails, keep the entity to safe-guard against dropping valid data
            english_entities.append(e)
            
    return english_entities

@PROCESSING_REGISTRY.register("immediate_hallucination_filter")
def immediate_hallucination_filter_step(entities: List[EntityState], worker: PipelineWorker) -> List[EntityState]:
    valid_entities = []
    
    for e in entities:
        sentences = e.sentences if e.sentences else []
        
        if len(sentences) >= 2:
            is_immediate_loop = (sentences[0] == sentences[1]) or (len(sentences) >= 3 and sentences[0] == sentences[2])
            
            if is_immediate_loop:                    
                continue  # Skip adding this entity to valid_entities
                
        valid_entities.append(e)
        
    return valid_entities

@PROCESSING_REGISTRY.register("agnostic_ner") #ignoring the subcrawl topic
def agnostic_ner_step(entity: List[EntityState], worker: PipelineWorker) -> List[EntityState]:
    model = worker.model
    tokenizer = worker.tokenizer
    #ignore that the sentences are bullet points
    #they end with a . anyways
    prompt = '''Extract a list of named entities from the following sentence: "{sentence}"
    RULES:
        - Output ONE entity per line
        - Output ONLY the entity text
        - Do NOT output sentences
        - Do NOT include verbs
        - Do NOT include explanations
        - Do NOT number items
        - Do NOT use punctuation 

        Return format:
        -Entity1
        -Entity2
        -Entity3
    Entities: 
        '''
    entityToSentence = [(e, s) for e in entity for s in e.sentences] # a flat mapping
    parser = RegexParser(r"(- .+\n?)+")

    prefix_fn = build_transformers_prefix_allowed_tokens_fn(
        tokenizer,
        parser
    )

    output_entities = list(entity)
    prompts = [prompt.format(sentence=s) for e, s in entityToSentence]
    results = usePromptBatchWithSingularPrefixFn(prompts, prefix_fn, model, tokenizer)
    for (e, s), result in zip(entityToSentence, results):
        children = extract_entities(result)
        e.children.extend(children)
        for child in children:
            newEntity = EntityState(
                query_entity=child,
                depth=e.depth + 1,
                facts="", 
                children=[],
                parent_entity=e.query_entity, 
                metadata={"initialized": True},
                triples=[]
            )
            e.children.append(newEntity.query_entity)
            output_entities.append(newEntity)
    return output_entities

@PROCESSING_REGISTRY.register("agnostic_ner_spacy_sents")
def agnostic_ner_spacy_sents_step(entity: List[EntityState], worker: PipelineWorker) -> List[EntityState]:
    nlp = worker.nlp
    output_entities = list(entity)
    EXCLUDED = {
        "DATE",
        "TIME",
        "CARDINAL",
        "ORDINAL",
        "MONEY",
        "PERCENT",
        "QUANTITY"
    }

    for e in entity:
        doc = nlp(e.facts)

        # populate sentences from the parsed doc instead of a separate splitting pass
        e.sentences = [sent.text.strip() for sent in doc.sents if sent.text.strip()]

        for sent_idx, sent in enumerate(doc.sents):
            if not sent.text.strip():
                continue

            nesFound = set()
            filteredNesFound = set()
            for ent in sent.ents:  # entities scoped to this sentence span
                nesFound.add(ent.text)
                if ent.label_ not in EXCLUDED and ent.text != e.query_entity:
                    filteredNesFound.add(ent.text)

            contextsToAdd = [{
                "child": child,
                "idx": sent_idx
            } for child in nesFound]
            e.child_contexts.extend(contextsToAdd)
            e.children.extend(filteredNesFound)

    for e in entity:
        for child in set(e.children):
            newEntity = EntityState(
                query_entity=child,
                depth=e.depth + 1,
                facts="",
                children=[],
                parent_entity=e.query_entity,
                metadata={"initialized": True},
                child_contexts=[],
                triples=[]
            )
            output_entities.append(newEntity)

    return output_entities

@PROCESSING_REGISTRY.register("agnostic_ner_spacy") #ignoring the subcrawl topic
def agnostic_ner_spacy_step(entity: List[EntityState], worker: PipelineWorker) -> List[EntityState]:
    nlp = worker.nlp

    output_entities = list(entity)

    EXCLUDED = {
        "DATE",
        "TIME",
        "CARDINAL",
        "ORDINAL",
        "MONEY",
        "PERCENT",
        "QUANTITY"
    }
    
    for e in entity:
        for sent_idx, sent in enumerate(e.sentences):
            doc = nlp(sent)
            nesFound = set()
            filteredNesFound = set()
            for ent in doc.ents:
                nesFound.add(ent.text)
                if not ent.label_ in EXCLUDED and ent.text != e.query_entity:
                    filteredNesFound.add(ent.text)
            contextsToAdd = [{
                "child" : child,
                "idx" : sent_idx
            }
            for child in nesFound]
            e.child_contexts.extend(contextsToAdd)
            e.children.extend(filteredNesFound) #on purpose, here no numbers are included
            
            
    for e in entity:
        for child in set(e.children): #might still have duplicates, because the previous step is per answer
            newEntity = EntityState(
                query_entity=child,
                depth=e.depth + 1,
                facts="", 
                children=[],
                parent_entity=e.query_entity, 
                metadata={"initialized": True},
                child_contexts=[],
                triples=[]
            )
            output_entities.append(newEntity)
    return output_entities

@PROCESSING_REGISTRY.register("ner")
def ner_extraction_step(entity: List[EntityState], worker: PipelineWorker) -> List[EntityState]:
    model = worker.model
    tokenizer = worker.tokenizer
    subcrawlTopic = "Babylon"
    #neDetectionPrompt = f'''Given a text: extract all named entities which are related to the topic of {subcrawlTopic} as a numbered list. Don't give any explanations. This is the text:'''
    #neDetectionPrompt = f'''Given a text, extract all named entities and output them as a numbered list. Only output the named entities, don't give any explanations. This is the text:'''
    neDetectionPrompt = f"""
        Extract named entities from the text.

        RULES:
        - Output ONE entity per line
        - Output ONLY the entity text
        - Do NOT output sentences
        - Do NOT include verbs
        - Do NOT include explanations
        - Do NOT number items
        - Do NOT use punctuation except inside names

        Return format:
        Entity1
        Entity2
        Entity3

        Text:
        """

    neDetectionToUseList = [neDetectionPrompt + '\n\n' + e.facts for e in entity]

    neListUnparsedList = usePromptBatch(neDetectionToUseList, model, tokenizer, max_new_tokens=256)
        
    neListList = []

    for neListUnparsed in neListUnparsedList:

        cleaned = re.sub(
            r"^\s*Named\s+entities\s*:?\s*",
            "",
            neListUnparsed,
            flags=re.IGNORECASE
        )

        lines = cleaned.splitlines()

        entities = []
        for line in lines:
            line = line.strip()

            if is_valid_entity(line):
                entities.append(line)

        neListList.append(entities)

    output_entities = list(entity) 
    for e, neList in zip(entity, neListList):
        for ne in neList:
            newEntity = EntityState(
                query_entity=ne,
                depth=e.depth + 1,
                facts="", 
                children=[],
                parent_entity=e.query_entity, 
                metadata={"initialized": True},
                triples=[]
            )
            e.children.append(newEntity.query_entity) 
            output_entities.append(newEntity)
    return output_entities

@PROCESSING_REGISTRY.register("ner_for_triples")
def ner_extraction_step_for_triples(entity: List[EntityState], worker: PipelineWorker) -> List[EntityState]:

    prompt = '''You are given a sentence in the context of the entity: "{entity}".

    Extract (subject, predicate, object) triples from the sentence following these rules:
    - Don't be too wordy
    - Separate multiple objects into separate triples (one object per triple).
    - Only extract factual triples. If no factual triple can be formed, return an empty list.
    - If the subject is a pronoun (e.g.: it, they, he, she) or a generic noun phrase referring back to the entity 
    (e.g.: "the ceremony", "the ritual", "the king", "the empire"), modify it with "{entity}" to make the subject explicit.
    - Even if the entity is not named in the sentence, you may use "{entity}" as the subject if it is clearly the topic.
    - Do not correct the sentence. Do not explain your answer.
    - Mark whether the object is a named entity. Do not mark dates or years as named entities.

    Sentence:
    {sentence}'''

    output_entities = list(entity) 
    for e in entity:
        e.sentences = extract_sentences(e.facts)

    for e in entity:
        for sent_idx, sentence in enumerate(e.sentences):
            formatted_prompt = prompt.format(entity=e.query_entity, sentence=sentence) 
            response = worker.client.chat.completions.create(
                model=worker.model_name,
                messages=[
                    {"role": "system", "content": "Extract factual triples only. Return structured output."},
                    {"role": "user", "content": formatted_prompt}
                ],
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "triples",
                        "strict": True,
                        "schema": {
                            "type": "object",
                            "properties": {
                                "triples": {
                                    "type": "array",
                                    "items": {
                                        "type": "object",
                                        "properties": {
                                            "subject": {"type": "string"},
                                            "predicate": {"type": "string"},
                                            "object": {"type": "string"},
                                            "object_is_named_entity": {"type": "boolean"}
                                        },
                                        "required": [
                                            "subject",
                                            "predicate",
                                            "object",
                                            "object_is_named_entity"
                                        ],
                                        "additionalProperties": False
                                    }
                                }
                            },
                            "required": ["triples"],
                            "additionalProperties": False
                        }
                    }
                },
                temperature=0.0
            )
            content = response.choices[0].message.content
            parsed = json.loads(content)

            if isinstance(parsed, dict):
                triple_list = parsed.get("triples", [])
            elif isinstance(parsed, list):
                triple_list = parsed
            else:
                triple_list = []

            try:   
                #e.triples.extend(triple_list)
                for triple in triple_list:
                    triple["sentence_idx"] = sent_idx  
                    e.triples.append(triple) #to ensure the index is set
                    if triple["object_is_named_entity"]:
                        newEntity = EntityState(
                            query_entity=triple["object"],
                            depth=e.depth + 1,
                            facts="", 
                            children=[],
                            parent_entity=e.query_entity, 
                            metadata={"initialized": True},
                            triples=[]
                        )
                        e.children.append(newEntity.query_entity) 
                        output_entities.append(newEntity)

            except json.JSONDecodeError:
                pass
            
    return output_entities

@PROCESSING_REGISTRY.register("ner_for_triples_with_subjects")
def ner_extraction_step_for_triples_enqueuing_subjects(entity: List[EntityState], worker: PipelineWorker) -> List[EntityState]:

    prompt = '''Given a topic and a sentence it is you task to extract (subject, predicate, object) triples from the sentence. 
    Follow these steps:
    1. Identify named entities in the sentence.
    2. Resolve pronouns and referring noun phrases to their antecedents.
    3. Extract factual (subject, predicate, object) triples using the resolved entities.
    3.1 You may split up complex objects into multiple triples with one object each, e.g. if the sentence has subclauses or conjunctions.
    3.2 Mark whether the object is a named entity. Do not mark dates or years as named entities.
    4. Return only the final triples.
    4.1 Don't be to wordy.
    4.2 Don't correct the triples. Don't correct the sentence. Don't explain your answer.
    Topic: {entity}
    Sentence: {sentence}'''

    output_entities = list(entity) 
    for e in entity:
        e.sentences = extract_sentences(e.facts)

    for e in entity:
        for sent_idx, sentence in enumerate(e.sentences):
            formatted_prompt = prompt.format(entity=e.query_entity, sentence=sentence) 
            response = worker.client.chat.completions.create(
                model=worker.model_name,
                messages=[
                    {"role": "system", "content": "Extract factual triples only. Return structured output."},
                    {"role": "user", "content": formatted_prompt}
                ],
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "triples",
                        "strict": True,
                        "schema": {
                            "type": "object",
                            "properties": {
                                "triples": {
                                    "type": "array",
                                    "items": {
                                        "type": "object",
                                        "properties": {
                                            "subject": {"type": "string"},
                                            "subject_is_named_entity": {"type": "boolean"},
                                            "predicate": {"type": "string"},
                                            "object": {"type": "string"},
                                            "object_is_named_entity": {"type": "boolean"}
                                        },
                                        "required": [
                                            "subject",
                                            "subject_is_named_entity",
                                            "predicate",
                                            "object",
                                            "object_is_named_entity"
                                        ],
                                        "additionalProperties": False
                                    }
                                }
                            },
                            "required": ["triples"],
                            "additionalProperties": False
                        }
                    }
                },
                temperature=0.0
            )
            content = response.choices[0].message.content
            parsed = json.loads(content)

            if isinstance(parsed, dict):
                triple_list = parsed.get("triples", [])
            elif isinstance(parsed, list):
                triple_list = parsed
            else:
                triple_list = []

            try:   
                #e.triples.extend(triple_list)
                for triple in triple_list:
                    triple["sentence_idx"] = sent_idx  
                    e.triples.append(triple) #to ensure the index is set
                    if triple["object_is_named_entity"]:
                        newEntity = EntityState(
                            query_entity=triple["object"],
                            depth=e.depth + 1,
                            facts="", 
                            children=[],
                            parent_entity=e.query_entity, 
                            metadata={"initialized": True},
                            triples=[]
                        )
                        e.children.append(newEntity.query_entity) 
                        output_entities.append(newEntity)
                    if triple["subject_is_named_entity"]:
                        newEntity = EntityState(
                            query_entity=triple["subject"],
                            depth=e.depth + 1,
                            facts="", 
                            children=[],
                            parent_entity=e.query_entity, 
                            metadata={"initialized": True},
                            triples=[]
                        )
                        e.children.append(newEntity.query_entity) 
                        output_entities.append(newEntity)

            except json.JSONDecodeError:
                pass
            
    return output_entities

@PROCESSING_REGISTRY.register("relatedness")
def relatedness_check_step(entity: List[EntityState], worker: PipelineWorker) -> List[EntityState]:
    model = worker.model
    tokenizer = worker.tokenizer
    #subcrawlTopic = "Babylon"
    subcrawlTopic = worker.subcrawlTopic
    allowed_outputs=[" yes", " no"]
    relatednessPrompts = [
        #f'Is the entity "{e.query_entity}" related to the topic of "{subcrawlTopic}"?'
        #f'Is "{e.query_entity}" related to "{subcrawlTopic}"? Answer only "yes" or "no".'
        f'Answer only "yes" or "no". Is "{e.query_entity}" related to the topic of "{subcrawlTopic}"?'
        for e in entity
    ]
    related = usePromptBatchConstrained(relatednessPrompts, allowed_outputs, model, tokenizer)
    output_entities = []
    for e, r in zip(entity, related):
        if r.strip() == "yes":
            output_entities.append(e)
    return output_entities

@PROCESSING_REGISTRY.register("relatedness_exp")
def relatedness_check_step(entity: List[EntityState], worker: PipelineWorker) -> List[EntityState]:
    model = worker.model
    subcrawlTopic = worker.subcrawlTopic

    # explanation of up to ~256 tokens worth of chars, then a forced final line
    regex_pattern = r"[\s\S]{20,900}\nAnswer:\s*(yes|no)\s*"

    prompts, sampling_params_list = [], []
    for e in entity:
        prompt = (
            f'Is "{e.query_entity}" relevant for the topic of "{subcrawlTopic}"? '
            f'Briefly explain your reasoning in 1-3 sentences, then on a new line '
            f'write "Answer: yes" or "Answer: no".'
        )
        formatted_prompt = model.get_tokenizer().apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        prompts.append(formatted_prompt)
        sampling_params_list.append(
            SamplingParams(
                temperature=0.0,
                seed=42,
                max_tokens=300,  # ~256 for explanation + room for the answer line
                structured_outputs=StructuredOutputsParams(regex=regex_pattern),
            )
        )

    outputs = model.generate(prompts, sampling_params_list)

    output_entities = []
    for e, output in zip(entity, outputs):
        text = output.outputs[0].text.strip()
        m = re.search(r"Answer:\s*(yes|no)", text, re.IGNORECASE)
        #decision = m.group(1).lower() if m else "UNPARSED"
        #print(f"[relatedness_exp] '{e.query_entity}' -> {decision} | {text}", flush=True)
        if m and m.group(1).lower() == "yes":
            e.metadata["relatedness_explanation"] = text
            output_entities.append(e)
    return output_entities

@PROCESSING_REGISTRY.register("dedup")
def deduplication_step(entity: List[EntityState], worker: PipelineWorker) -> List[EntityState]:
    conn = worker.conn
    result_entities = []
    for e in entity:
        if conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT EXISTS(
                    SELECT 1 FROM entities WHERE query_entity = ?
                )
            """, (e.query_entity,))
            exists = cursor.fetchone()[0]
            if not exists:
                cursor.execute("INSERT INTO entities (query_entity, depth, facts, children, parent_entity) VALUES (?, ?, ?, ?, ?)", 
                               (e.query_entity, e.depth, e.facts, ','.join(e.children), e.parent_entity))
                conn.commit()
                result_entities.append(e)
    return result_entities

@PROCESSING_REGISTRY.register("no_db_dedup")
def no_db_dedup_step(entity: List[EntityState], worker: PipelineWorker) -> List[EntityState]:
    #this is dirty, but I just want to quickly check if duckdb is slowing everything down
    #if so I will remove duckdb from the pipeline and use a normal set instead
    if not hasattr(worker, 'seen'):
        worker.seen = set()
    
    results = []
    for e in entity: #always remember, entity is a list, I know ... the naming is confusing
        if e.query_entity not in worker.seen:
            worker.seen.add(e.query_entity)
            results.append(e)
    return results

@PROCESSING_REGISTRY.register("depth_filter")
def depth_filtering_step(entity: List[EntityState], worker: PipelineWorker) -> List[EntityState]:
    #this function filters til a certain depth and only return entities where the facts are not set
    return [e for e in entity if e.depth <= 3 and len(e.facts) == 0] # we filter for entities which don't have facts yet, because those are the ones we want to generate facts for in the next iteration

@PROCESSING_REGISTRY.register("write_back")
def write_back_step(entity: List[EntityState], worker: PipelineWorker) -> List[EntityState]:
    #this function returns the entities which contain facts, since we then know that they went through the loop
    return [e for e in entity if len(e.facts) > 0]

def usePromptBatch(prompts, model, tokenizer, max_new_tokens=1024):
    # Convert raw strings into Hugging Face chat structures
    chat_prompts = []
    for p in prompts:
        messages = [{"role": "user", "content": p}]
        # tokenize=False gives us the raw string format with <|user|> ... <|assistant|>
        chat_str = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        chat_prompts.append(chat_str)

    inputs = tokenizer(
        chat_prompts, 
        return_tensors="pt", 
        padding=True, 
        truncation=True
    ).to(model.device)

    with torch.no_grad():
        output_tokens = model.generate(
            **inputs,             
            max_new_tokens=max_new_tokens,  
            do_sample=False,      
            pad_token_id=tokenizer.pad_token_id
        )

    decoded_outputs = []
    input_length = inputs["input_ids"].shape[1]
    
    for tokens in output_tokens:
        # Only decode what the model actually generated after the prompt
        generated_tokens = tokens[input_length:]
        decoded_text = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
        decoded_outputs.append(decoded_text)

    return decoded_outputs

def usePromptBatchWithPrefixFns(prompts, prefix_fns, model, tokenizer, max_new_tokens=1024):
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    chat_prompts = []
    for p in prompts:
        messages = [{"role": "user", "content": p}]
        chat_str = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        chat_prompts.append(chat_str)

    inputs = tokenizer(
        chat_prompts, 
        return_tensors="pt", 
        padding=True, 
        truncation=True
    ).to(model.device)

    def batch_prefix_allowed_tokens_fn(batch_id, input_ids):
        current_prefix_fn = prefix_fns[batch_id]
        return current_prefix_fn(batch_id, input_ids)

    with torch.no_grad():
        output_tokens = model.generate(
            **inputs,             
            max_new_tokens=max_new_tokens,  
            do_sample=False,      
            pad_token_id=tokenizer.pad_token_id,
            prefix_allowed_tokens_fn=batch_prefix_allowed_tokens_fn 
        )

    decoded_outputs = []
    input_length = inputs["input_ids"].shape[1] 
    for tokens in output_tokens:
        generated_tokens = tokens[input_length:] 
        decoded_text = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
        decoded_outputs.append(decoded_text)

    return decoded_outputs


def usePromptBatchWithSingularPrefixFn(prompts, prefix_fn, model, tokenizer, max_new_tokens=1024):
    inputs = tokenizer(
    prompts, 
    return_tensors="pt", 
    padding=True, 
    truncation=True
    ).to(model.device)

    batched_prefix_fn = None
    if prefix_fn is not None:
        batched_prefix_fn = lambda batch_id, input_ids: prefix_fn(batch_id, input_ids)

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,  
            do_sample=False,
            prefix_allowed_tokens_fn=batched_prefix_fn,
            pad_token_id=tokenizer.pad_token_id,
        )

    decoded_texts = []
    prompt_length = inputs["input_ids"].shape[1]

    for sequence in output:
        generated_tokens = sequence[prompt_length:] 
        
        text = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
        decoded_texts.append(text)

    return decoded_texts

class AllowedTokensProcessor(LogitsProcessor):
    def __init__(self, allowed_ids):
        self.allowed_ids = allowed_ids

    def __call__(self, input_ids, scores):
        mask = torch.full_like(scores, float("-inf"))
        mask[..., self.allowed_ids] = 0
        return scores + mask
    
def usePromptBatchConstrained(prompts, allowed_outputs, model, tokenizer):
    chat_prompts = []
    for p in prompts:
        messages = [{"role": "user", "content": p}]
        chat_str = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        chat_prompts.append(chat_str)

    # Note: We keep add_special_tokens=False because apply_chat_template handled formatting strings already
    inputs = tokenizer(
        chat_prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        add_special_tokens=False
    ).to(model.device)

    allowed_ids = []
    for a in allowed_outputs:
        ids = tokenizer.encode(a, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"Allowed output '{a}' is not single-token: {ids}")
        allowed_ids.append(ids[0])

    processor = AllowedTokensProcessor(allowed_ids)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=1,
            do_sample=False,
            logits_processor=[processor],
        )

    generated_tokens = [outputs[i, -1] for i in range(len(prompts))]

    return [tokenizer.decode(tok) for tok in generated_tokens]


def is_valid_entity(x: str) -> bool:
    x = x.strip()

    if not x:
        return False

    # remove obvious headers -> model dependent
    if re.match(r"(?i)^named entities:?", x) or re.match(r"(?i)^entities:?", x):
        return False

    # reject sentence-like structures
    if any(v in x.lower() for v in [" was ", " is ", " were ", " are ", " conquered ", " killed ", " was "]):
        return False

    # reject long clauses -> might be sentences
    if len(x.split()) > 6:
        return False

    # reject outputs with punction at the end -> could be a sentence
    if x.endswith("."):
        return False

    # reject numbering remnants
    if re.match(r"^\d+\.", x):
        return False

    return True

def extract_sentences(facts_text):
    numbered_parts = re.split(r'\s*\d+\.\s*', facts_text)
    numbered_parts = [p.strip() for p in numbered_parts if p.strip()]

    if len(numbered_parts) <= 1:
        numbered_parts = [facts_text]

    sentences = []

    for part in numbered_parts:
        split_sentences = re.split(r'(?<=[.!?])\s+', part)

        for s in split_sentences:
            s = s.strip()
            if s:
                sentences.append(s)

    return sentences

def extract_bullet_points(facts_text):
    # Split on either:
    # 1. A newline followed by optional spaces and a hyphen: \n\s*-
    # 2. A standalone hyphen at the start of the string or inline: -
    # We use a lookahead (?=\s*\S) to make sure there is actual text after it
    bullet_points = re.split(r'(?:\n\s*-|-\s*)(?=\s*\S)', facts_text)
    
    # Strip whitespace and discard any empty strings
    return [bp.strip() for bp in bullet_points if bp.strip()]

def extract_bullet_points_light_enforced(text):
    bullets = []
    current = []

    for line in text.splitlines():
        if re.match(r"^\s*-\s+", line):
            if current:
                bullets.append(" ".join(current))
            current = [re.sub(r"^\s*-\s+", "", line).strip()]
        elif current:
            current.append(line.strip())

    if current:
        bullets.append(" ".join(current))

    return bullets

def extract_entities(facts_text):
    bullet_points = re.split(r'(?:\n\s*-|-\s*)(?=\s*\S)', facts_text)
    
    return [bp.strip().rstrip('.') for bp in bullet_points if bp.strip()]