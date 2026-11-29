from dotenv import load_dotenv

from langgraph_learn.chat_checkpoint_by_chatgpt import run_chatbot
load_dotenv()

from fastapi import FastAPI, Query
from .client.rq_client import queue
from .queues.worker import process_query



app = FastAPI()


@app.get('/')
def root():
    return {"status": 'Server is up and running'}

@app.post('/chat')
def chat(
        query: str = Query(..., description="The chat query of user")
):
    # here we are enqueueing the process_query function with the user's query as an argument. 
    # This means that when a user sends a chat query, it will be processed asynchronously by a worker in the background,
    #  allowing the server to handle other requests without waiting for the processing to complete.
    job = queue.enqueue(process_query, query)

    return { "status": "queued", "job_id": job.id }

@app.get('/job-status')
def get_result(
        job_id: str = Query(..., description="Job ID")
):
    job = queue.fetch_job(job_id=job_id)
    result = job.return_value()
    
    return { "result":  result}

@app.get('/run-chatbot')
async def run_chatbot_endpoint(user_input: str = Query(..., description="The chat query of user")):
    job = queue.enqueue(run_chatbot, user_input)
    # result = await run_chatbot(user_input)
    return { "status": "queued", "job_id": job.id }