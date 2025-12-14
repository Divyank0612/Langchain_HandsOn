from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate 
from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama

load_dotenv()


def main():
    information = """John Felix Anthony Cena (/ˈsiːnə/ SEE-nə; born April 23, 1977) is an American actor, rapper, and retired professional wrestler. In wrestling, he performed for WWE from 2001 to 2025, and remains with the company as a brand ambassador. He is also a 17-time professional wrestling world champion, having the most world title reigns as recognized by WWE,[7] and is widely regarded as the greatest professional wrestler of all time.[8][9][10][11]

Originally pursuing a bodybuilding career, Cena began professional wrestling in 1999 and signed with WWE in 2001, where he began in its then-developmental territory Ohio Valley Wrestling (OVW). After debuting on the main roster on SmackDown! in 2002, he rose to prominence as a brash, heel rapper[12] before becoming the company's franchise player from the mid-2000s to the mid-2010s.[13][14] He wrestled on a part-time schedule from 2017 until his retirement tour in 2025, and wrestled his final match at Saturday Night's Main Event XLII on December 13, 2025. His run as a face from 2003 to 2025 was the longest continuous portrayal of a heroic character in WWE history.

Cena held numerous championships and accomplishments in WWE, including a record 14 reigns with the WWE Championship, three reigns with the now-defunct World Heavyweight Championship, five reigns with the WWE United States Championship, one reign with the WWE Intercontinental Championship, two reigns with the now-defunct World Tag Team Championship, and two reigns with the WWE Tag Team Championship. He is also the 35th Triple Crown and 25th overall Grand Slam champion, in addition to being a two-time Royal Rumble and one-time Money in the Bank winner. He headlined multiple major WWE pay-per-view and livestreaming events, including its flagship event, WrestleMania, six times (22, 23, 27, 28, 29, and 41 – Night 2). Cena's full-time career received mixed critical and audience reception, with praise for his character work and promotional skills but criticism for his perceived over-representation and on-screen dominance relative to other wrestlers. In contrast, his later career was more positively received.

Cena began acting in 2006 and has done both comedy and action films, receiving praise for his roles in Trainwreck (2015), Blockers (2018), and The Suicide Squad (2021). He has also starred in films such as The Marine (2006), Bumblebee (2018), and F9 (2021), as well as portraying the title character in the superhero series Peacemaker (2022–2025). In music, he released the rap album You Can't See Me in 2005, which peaked at No. 15 on the Billboard 200. Cena is also known for his charity work, granting more than 650 wishes for the Make-A-Wish Foundation, the most in the organization's history.
"""

    summary_template = """given the information {information} provide me these two things
1. A short summary about the person
2. 5 intresting facts about the person"""

    prompt_summary_Template = PromptTemplate(input_variable={"information"}, template =summary_template)
    # llm = ChatOpenAI(temperature=0, model = "gpt-5")
    llm = ChatOllama(temperature=0, model = "gemma3:1b")

    chain = prompt_summary_Template | llm
    response = chain.invoke(input={"information":information})
    print(response.content)


if __name__ == "__main__":
    main()
 