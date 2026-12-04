from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, LogitsProcessor
import torch
import json
from collections import defaultdict
import argparse
import re
import os

def main():

    parser = argparse.ArgumentParser(description="MiniCrawl")
    parser.add_argument("--topic", type=str, default="Naruto", help="Sub-crawl topic")
    parser.add_argument("--depth", type=int, default=3, help="Max depth")
    parser.add_argument("--query_model", type=str, default="allenai/OLMo-2-0425-1B-Instruct", help="Model for query generation and relatedness checks")
    parser.add_argument("--ne_model", type=str, default="allenai/Olmo-3.1-32B-Instruct", help="Model for named entity recognition")
    args = parser.parse_args()

    subcrawlTopic = args.topic
    maxDepth = args.depth
    queryModelName = args.query_model
    neModelName = args.ne_model

    query_tokenizer = AutoTokenizer.from_pretrained(queryModelName, use_fast=False) # use_fast=False because the fast tokenizer is sometimes weird
    query_tokenizer.padding_side = "left"
    query_tokenizer.pad_token = query_tokenizer.eos_token

    query_model = AutoModelForCausalLM.from_pretrained(
        queryModelName,
        device_map="auto",
        do_sample=False,
    )

    ne_tokenizer = AutoTokenizer.from_pretrained(
        neModelName,
        use_fast=False
    )

    ne_tokenizer.padding_side = "left"
    ne_tokenizer.pad_token = ne_tokenizer.eos_token

    ne_model = AutoModelForCausalLM.from_pretrained(
        neModelName,
        device_map="auto",
        do_sample=False,
    )

    #Steps: 
    # 1. Generate bullet points
    # 2. Identify NEs in the generated bullet points
    # 3. check if the bullet point is related to the crawl topic
    # 4. if it is related, repeat step 1

    bulletPointPromptPrefix = '''What are facts in the form of bullet points about '''
    # + Entity +
    bulletPointPromptSuffix = '''?

    1. ''' # think about adding the 1. back to the output for the sake of parsing

    #neDetectionPrompt = f'''Given a text: extract all named entities which belong to the topic {subcrawlTopic} as a numbered list.
    #This is the text: '''
    neDetectionPrompt = f'''Given a text: extract all named entities which are related to the topic of {subcrawlTopic} as a numbered list. Don't give any explanations. This is the text:'''

        
    def usePromptBatch(prompts, model, tokenizer, max_new_tokens=1024):
        inputs = tokenizer(
        prompts, 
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

        input_lengths = inputs["attention_mask"].sum(dim=1)

        decoded_outputs = [
            tokenizer.decode(tokens[input_lengths[i]:], skip_special_tokens=True)
            for i, tokens in enumerate(output_tokens)
        ]
        
        return decoded_outputs
    
    class AllowedTokensProcessor(LogitsProcessor):
        def __init__(self, allowed_ids):
            self.allowed_ids = allowed_ids

        def __call__(self, input_ids, scores):
            mask = torch.full_like(scores, float("-inf"))
            mask[:, self.allowed_ids] = 0
            return scores + mask

    def usePromptBatchConstrained(prompts, allowed_outputs, model=query_model, tokenizer=query_tokenizer):
        inputs = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            add_special_tokens=False
        ).to(model.device)

        allowed_ids = []

        for a in allowed_outputs:
            ids = tokenizer.encode(a, add_special_tokens=False)

            if len(ids) != 1:
                raise ValueError(
                    f"Allowed output '{a}' is not single-token: {ids}"
                )

            allowed_ids.append(ids[0])

        processor = AllowedTokensProcessor(allowed_ids)

        outputs = model.generate(
            **inputs,
            max_new_tokens=1,
            do_sample=False,
            logits_processor=[processor],
        )

        input_lengths = inputs["attention_mask"].sum(dim=1)

        generated_tokens = [
            outputs[i, input_lengths[i]]
            for i in range(len(prompts))
        ]

        return [
            tokenizer.decode(tok)
            for tok in generated_tokens
        ]

    topicRelatednessPromptPrefix = '''Say 'yes' if the entity '''
    # + NE + 
    topicRelatednessPromptAffix = ''' is related to''' 

    # + subCrawlTopic +

    topicRelatednessPromptSuffix = ''' and 'no' otherwise.

    '''

    results = defaultdict(list) #structure: entity: [Occurrences:  depth, response, child entities]
    workingSet = [(subcrawlTopic, 0)]

    def buildOccurence(depth, response, childEntities):
        return {
            "depth": depth, #should be int
            "response": response, #should be a string
            "childEntities": childEntities #should be a list of strings
        }

    allowed_outputs=[" yes", " no"]
    #note: in this test run we don't use any dedup or canonicalization
    #DOES THIS TERMINATE??? -> it should 
    while len(workingSet) > 0:
        currentDepth = workingSet[0][1]
        if currentDepth > maxDepth:
            break
        currentEntities = [e for e, d in workingSet if d == currentDepth]
        workingSet = [(e, d) for e, d in workingSet if d != currentDepth]
        bulletPointPrompts = [bulletPointPromptPrefix + entity + bulletPointPromptSuffix for entity in currentEntities]

        bulletPointsList = usePromptBatch(bulletPointPrompts, model=query_model, tokenizer=query_tokenizer)
        bulletPointList = ['1. ' + bp for bp in bulletPointsList]
        neDetectionToUseList = [neDetectionPrompt + '\n\n' + bp for bp in bulletPointList]

        neListUnparsedList = usePromptBatch(neDetectionToUseList, model=ne_model, tokenizer=ne_tokenizer, max_new_tokens=256)
        
        neListList = [
            [
                re.sub(r"^\s*[\-\*\d\.\)\:]+\s*", "", ne).strip()
                for ne in neListUnparsed.split('\n')
                if ne.strip()
            ]
            for neListUnparsed in neListUnparsedList
        ]

        flatNEList = [
            ne
            for sublist in neListList
            for ne in sublist
        ]

        relatednessPrompts = [
            topicRelatednessPromptPrefix + ne + topicRelatednessPromptAffix + subcrawlTopic + topicRelatednessPromptSuffix
            for ne  in flatNEList
        ]
        
        related = usePromptBatchConstrained(relatednessPrompts, allowed_outputs, model=query_model, tokenizer=query_tokenizer)
        for r, ne in zip(related, flatNEList):
            if r.strip() == "yes" and currentDepth < maxDepth:
                workingSet.append((ne, currentDepth + 1))
        for entity, bp, ne in zip(currentEntities, bulletPointList, neListList):
            results[entity].append(buildOccurence(currentDepth, bp, ne))

    with open("standardMiniCrawl" + subcrawlTopic + ".json", "w") as f: 
        json.dump(results, f, indent=4)

if __name__ == "__main__":
    main()