import streamlit as st
from backend_with_sqlite import chatbot, retrive_all_thread
from langchain_core.messages import HumanMessage, AIMessage
import uuid


def generate_thread_id():
    thread_id = uuid.uuid4()
    return thread_id 

def reaset_chat():
    thread_id = generate_thread_id()
    st.session_state['thread_id'] = thread_id
    add_thread(st.session_state['thread_id'])
    st.session_state['message_history'] = []

def add_thread(thread_id):
    if thread_id not in st.session_state['chat_threads']:
        st.session_state['chat_threads'].append(thread_id)

def load_conv(thread_id):
    return chatbot.get_state(config={'configurable': {'thread_id': thread_id}}).values['messages']

# In LLMs streaming means the model starts sending tokens (words) as soon as they're generated, instead of waiting
# for the entire response to be ready before returning it.

config = {'configurable': {'thread_id': 'thread_id1'}}

if 'message_history' not in st.session_state:
    st.session_state['message_history'] = []

if 'thread_id' not in st.session_state:
    st.session_state['thread_id'] = generate_thread_id()

if 'chat_threads' not in st.session_state:
    st.session_state['chat_threads'] = retrive_all_thread()

add_thread(st.session_state['thread_id'])

st.sidebar.title('LangGraph Chatbot')
if st.sidebar.button('New Chat'):
    reaset_chat()
st.sidebar.header('My conversations')

for thread_id in st.session_state['chat_threads']:
    if st.sidebar.button(str(thread_id)):
        st.session_state['thread_id'] = thread_id
        messages = load_conv(thread_id=thread_id)

        temp_messages = []

        for message in messages:
            if isinstance(message, HumanMessage):
                role='user'
            else:
                role='assistant'
            temp_messages.append({'role': role, 'content': message.content})

        st.session_state['message_history'] = temp_messages



for message in st.session_state['message_history']:
    with st.chat_message(message['role']):
        st.text(message['content'])

user_input = st.chat_input('Type here')

if user_input:
    st.session_state['message_history'].append({'role': 'user', 'content': user_input})
    with st.chat_message('user'):
        st.text(user_input)

    config = {'configurable': {'thread_id': st.session_state['thread_id']}}

    # with st.chat_message('assistant'):

    #     ai_message = st.write_stream(
    #         message_chunk.content for message_chunk, metadata in chatbot.stream(
    #             {'messages': [HumanMessage(content=user_input)]},
    #             config= config,
    #             stream_mode= 'messages'
    #         )
    #     )

    # st.session_state['message_history'].append({'role': 'assistant', 'content': ai_message})

    with st.chat_message('assistant'):
        def ai_only_stream():
            for msg_chunk, metadata in chatbot.stream(
                {'messages': [HumanMessage(content=user_input)]},
                config=config,
                stream_mode='messages'
            ):
                if isinstance(msg_chunk, AIMessage):
                    yield msg_chunk.content

        ai_msg = st.write_stream(ai_only_stream())

    st.session_state['message_history'].append({'role': 'assistant', 'content': ai_msg})