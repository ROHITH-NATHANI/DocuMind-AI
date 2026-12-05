"""Evaluate JSONL records containing question, answer, contexts, reference."""
import argparse,asyncio,json,os
from dotenv import load_dotenv
from openai import AsyncOpenAI
from ragas.llms import llm_factory
from ragas.metrics.collections import Faithfulness,ContextPrecision

async def main():
    load_dotenv();p=argparse.ArgumentParser();p.add_argument('file');a=p.parse_args()
    client=AsyncOpenAI(api_key=os.environ['GROQ_API_KEY'],base_url='https://api.groq.com/openai/v1')
    llm=llm_factory(os.getenv('GROQ_MODEL','openai/gpt-oss-20b'),client=client)
    faith=Faithfulness(llm=llm);precision=ContextPrecision(llm=llm)
    with open(a.file,encoding='utf-8') as f:
        for line in f:
            row=json.loads(line)
            x=await faith.ascore(user_input=row['question'],response=row['answer'],retrieved_contexts=row['contexts'])
            y=await precision.ascore(user_input=row['question'],reference=row['reference'],retrieved_contexts=row['contexts'])
            print(json.dumps({'question':row['question'],'faithfulness':x.value,'context_precision':y.value}))
if __name__=='__main__':asyncio.run(main())
