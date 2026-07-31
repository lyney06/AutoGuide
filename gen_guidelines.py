import os 
import openai 
from joblib import Memory 
from pdb import set_trace as st
openai.api_key = os.environ["OPENAI_API_KEY"]
memory = Memory('cachedir', verbose=0)

@memory.cache
def llm(prompt, model_name, temperature=0.08, max_tokens=128, stop=None):
    if model_name.startswith("text-davinci") or ('instruct' in model_name):
        response = openai.Completion.create(
            model=model_name,
            prompt=prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=1,
            frequency_penalty=0.0,
            presence_penalty=0.0,
            stop=stop,
        )
        return response["choices"][0]["text"]
    else:
        response = openai.ChatCompletion.create(
            model=model_name,
            messages = [{'role': 'user', 'content': prompt}],
            temperature=temperature,
            max_tokens=max_tokens,
            stop=stop,
        )
    return response["choices"][0]['message']['content']

guideline_prompt = """You are an autonomous intelligent agent tasked with navigating a web browser. At each time step, you need to generate one action given the current observation. 
The actions you can perform fall into 3 categories:

1. Page Operation Actions:
`click [id]`: This action clicks on an element with a specific id on the webpage.
`type [id] [content] [press_enter_after=0|1]`: Use this to type the content into the field with id. By default, the "Enter" key is pressed after typing unless press_enter_after is set to 0.
`press [key_comb]`:  Simulates the pressing of a key combination on the keyboard (e.g., Ctrl+v).
`scroll [direction=down|up]`: Scroll the page up or down.

2. URL Navigation Actions:
`goto [url]`: Navigate to a specific URL.
`go_back`: Navigate to the previously viewed page.

3. Completion Action:
`stop [answer]`: Issue this action when you believe the task is complete. If the objective is to find a text-based answer, provide the answer in the bracket. If no text-based answer is required, directly answer ```stop```. If you believe the task is impossible to complete, provide the answer as "N/A" in the bracket.

4. Help Action:
`record [information]`: This action does nothing to the environment. If you find some information that you want to record for later use, for example a url that you want to text to somewhere, you can generate this action.

You just finished a task but failed. For this failed task, we provide a human demonstration for you. Please compare the demonstration action with your generated action at each timestep, reason about the intention of the correct action, and then geneate an action guideline for future tasks to avoid the same mistake and make the future tasks successful. 

Here's the information you'll have:
1. The current observation:
* OBSERVATION: the tabs you have opened, followed by the current web page's accessibility tree, which is a simplified representation of the webpage, providing key information.
* URL: The current web page's URL, which is the link of the page you're currently on.
* OBJECTIVE: The task objective, which is the task you're trying to complete.
* PREVIOUS ACTIONS: a sequence of past actions that you performed.

2. A summarization of the current context: What is the current context in short phrase. 

3. The action you generated at this timestep in the failed run, as well as your resoning for this action. 

4. The correct action that you should take.

5. Previous Actions on the same page, together with the corresponding observations.

6. Demonstration actions in later timesteps on the same page, together with the corresponding observations.

Based on the information, please generate a short and concise guideline that guide you to issue the correct action. Here are some requirements: 
REQUIREMENT 1: (IMPORTANT!!!) The guideline should be general enough to generalize to all similar tasks, not only this task. Therefore do not include any task-specific information in your guideline, for example a user name, a specific forum or biography, the specific text you want to enter, or any number ID in [] in front of each element, for example [123], the numbers are randomly generated therefore never include them in your guideline, and a subreddit name iphone, becuase other tasks may be about other subreddits.
However, for other non-specific elements like "link 'Forums'" or "button 'Create submission'", you should specifically include them in the EXACT TEXT in your guideline, including both the type(such as button/link/textbox) and the name(for example 'Create submission').
You should also describe the position of the element of interest, for example: click on the "link 'Forums'", which locates at the early part of the observation, right above link 'Wiki', with action ```click [link_id]```.

REQUIREMENT 2: When referring to a url in your guideline, specify it as detailed as possible, only replace the task specific information as a palceholder, for example, replace a forum 'iphone' with <forum_name> and specify the url in full, starts with http://. 

REQUIREMENT 3: 
The guideline should be less than 256 tokens, and in this format: "when in what status, if you want to (but ...), (after you have ...), you can ... The correct action format to do this is ```...```".
For the "when in what status" part, use the exact words in "A summarization of the current context". 
For the "if you want to ..." and "you can ... " part, please refer to "the previous actions" and "Demonstration actions in later steps" to generate more accurate descriptions of your purpose and the sequence of actions to achieve the purpose. In the end you should write out the correct action format in ``````, for example ```type [id] [content] [1]```.

REQUIREMENT 4: 
VERY IMPORTANT: If the "Previous Actions on the same page" or  "Demonstration actions in later timesteps on the same page" is not empty, MAKE SURE to emphasize the order of the actions, do not miss any single action, and put them in step a. step b. step c. ..., for example 'if you want to ...　(but ...), you should do these sequentially: step a. ... the correct action format to do this is ```...```, step b. ... the correct action format to do this is ```...``` step c. ... he correct action format to do this is ```...```" YOU MUST list "5. Previous Actions on the same page", "4. The correct action that you should take" and "6. Demonstration actions in later timesteps on the same page" SEQUENTIALLY, DO NOT MISS A SINGLE OF THEM, it is especially IMPORTANT that you DO NOT miss "Demonstration actions in later timesteps on the same page", for example if it shows Demonstration action for Previous step 1 and 2, you should put them in a. and b. and then put the action for the current timestep as step c. For each of the action is step a. step b. step c. ..., you should follow the requirement above by clearly writing out the element of interest, its position, the action you should take, correct action format, all of them. Every single action should be put inside ```...```, but NEVER INCLUDE THE SPECIFIC NUMBER ID, for example [123]! The "(but ...)" part can be important, for example when on the All forums page of a Reddit-like Platform, you only scroll [down] once if you CANNOT find the desired subreddit, otherwise you don't need to do it, pay attention the reasoning of "The correct action that you should take" to fill in the (but...) part! 

REQUIREMENT 5: Only speicify what to do or what not to do, don't explain why. Please strictly adhere to the 'correct action that you should take', do not propose other actions.

REQUIREMENT 6: clearly specify when to issue a stop action when the stop action is either the correct action or in the 'Demonstration actions in later steps on the same page.', do not specify the 'answer' in 'stop [answer]' because answer is different for different tasks, and do not mention anything about stop if this action is neither in "The correct action that you should take." nor "Demonstration actions in later steps on the same page.". 

Here are the information you need:
1. The current observation:
{observation}

2. Summarization of the current context:
{summarization}

3. The action you generated in the failed run and your reasoning about why you generated this action:
{predicted_action}

4. The correct action that you should take: 
{demo_action}

5. Previous Actions on the same page, together with the corresponding observations:
{prev_actions}

6. Demonstration actions in later steps on the same page, together with the observations:
{later_actions}


Please put your answer in this format: \nReasoning: ... \nGuideline: ...
"""

def gen_guideline(observation,
                  summarization,
                  predicted_action,
                  demo_action,
                  guidelines,
                  later_actions,
                  prev_actions,
                  mode='ours'):
    observation = observation.split('STATE SUMMARIZATION: ')[0]
    prompt = guideline_prompt.format(observation=observation,
                                    summarization=summarization,
                                    predicted_action=predicted_action,
                                    demo_action=demo_action,
                                    later_actions=later_actions,
                                    prev_actions=prev_actions,
                                    )
    answer = llm(prompt=prompt, model_name='gpt-4-1106-preview', max_tokens=512)
    print(f"\033[33mReasoning and Guideline\033[0m: \n{answer}")
    assert 'Guideline' in answer, 'Guideline format not correct'
    guideline = ''.join(answer.split('\nGuideline:')[1:]).lstrip()
    guidelines[summarization][guideline][0] += 1
    return guidelines


select_prompt = f"""You are an autonomous intelligent agent tasked with navigating a web browser. At each time step, you need to generate one action given the current observation. 
You will be equipped with the following resources:
1. A list of action guidelines with valuable guidelines. 
2. The intent of the task, which is the objective/goal that you should achieve. 
3. Trajectory history, which includes the current observation and a sequence of past actions.
Not all guidelines are useful to generate the next action. Please select the guidelines that are useful and relevant to the next action given the current observation and past actions.
"""

def select_guidelines(obs, 
                      intent,
                      prev_actions,
                      guideline_book, 
                      guideline_book_list,
                      ):
    prompt = select_prompt
    prompt += f'\nObservation: {obs}'
    prompt += f'\nPast Actions: {prev_actions}'
    prompt += f'\nIntent: {intent}'
    prompt += f'\nGuidelines: {guideline_book}'
    prompt += "\nTo generate the next action, which guidelines from the provided guidelines are MOST useful to directly tell you what to do for the next action? For example, has the same purpose as what you think you should do now. You should select 3 guidelines. Put the number indices of the selected guidelines in a python list. For example if you want to select guideline 1, 2 and 5, answer [1, 2, 5]. If none of them are directly relevant, answer []. "
    prompt += "Directly return the python list as your answer. Do not give reasoning. \nAnswer:"
    selected_guidelines_combo = llm(prompt, 
                                    model_name='gpt-4-1106-preview', 
                                    temperature=0, 
                                    max_tokens=512
                                    )
    
    selected_guidelines_combo = selected_guidelines_combo.split('[')[-1].split(']')[0]
    if not selected_guidelines_combo:
        return ''
    selected_guidelines_combo = [int(float(x)) for x in selected_guidelines_combo.split(',')]
    selected_guidelines_combo_str = ''
    selected_guidelines_combo_lst = []
    for i, idx in enumerate(selected_guidelines_combo):
        print(i, idx)
        if idx > len(guideline_book_list) or idx <= 0:
            print(f'\033[33mWarning\033[0m: Index out of bound')
            st()
        else:
            selected_guidelines_combo_str += f"Guideline {i+1}. {guideline_book_list[idx-1]}\n"
            selected_guidelines_combo_lst.append(guideline_book_list[idx-1])

    return selected_guidelines_combo_str

