"""Third round of wordings: rarer words, slang and typing slips. more_words.py puts them into rows that already exist, so no
simulation is needed. Training only."""
from .phrases2 import L

WORDS = {
"next_step": L("""
alright, and after that?
okay what comes after
what else
what else is there
anything else I should do
what remains
where to click
what should I click now
what button do I press
this is my first time here
I have never used this before
I'm a beginner, help me start
kick things off
let's get started
get me started
show me around
take me by the hand
tell me the way forward
how to go further
what would be wise now
what is your advice now
your advice please
give me some advice
advise me on this situation
I am finished with this, what is next
done, next?
finished. what now?
that's done, now?
wat next
whats nxt
nxt step?
how do i proceed futher
what shall we do now
what shall I do
kindly tell the next step
please guide what to do further
"""),
"cope": L("""
can it take the hit
does it withstand the hit
will the policy withstand it
can the policy tolerate this
does the policy cope
will the policy endure
will it be alright
are we going to make it
are we out of the woods
have we recovered
is the crisis over with this policy
does the final policy beat the disruption
does the final policy defeat this disruption
the final policy overcomes this no?
so final policy is enough to face this
so this is solved then
so the disruption is under control?
is the situation under control
can the final policy tackle this
is this policy able to tackle the disruption
will this policy be able to manage
is this policy effective
how effective is the policy
is it effective here
is the policy doing its work
does the policy keep us running
do we stay in business with this
how fast do we come out of it
how many weeks till we are fine
how many weeks until we are normal
when will it end
when is it over
can it surive this
will it handel this
policy is good enough or not?
is this policy sufficient to face the problem
"""),
"runany": L("""
fire up a disruption
play a scenario
play something
start something
generate a scenario
generate a disruption
create a scenario for me
invent a disruption
throw something at the network
throw a problem at us
cause some trouble
mess with the network
let's see some action
let us play a crisis
give me a sample
sample scenario please
any scenario
any example is ok
whatever event you want
event of your choosing
go for any disruption
then show it to me
then demonstrate it
okay show it
i want one more disruption
do one more
once more with something else
run a tset scenario
simualte something
run any one scenario
kindly run one scenario
"""),
"runcope": L("""
trial this policy
trial run of the policy please
give my policy a go
let the policy face a disruption
let my policy face a crisis
play a scenario against this policy
see if my policy passes a test
does my policy pass a test? run one
examine this policy in a disruption
evaluate this policy on a scenario
evaluate the final policy
evaluate the policy with a simulation
assess this policy with a disruption
demonstrate this policy in a scenario
fire a disruption at my policy
hit this policy with a disruption
use the final policy and run a scenario
take this policy and simulate a disruption
run a sample scenario using the policy
run one scenario with the final policy
ok now run a test with it
run a tset scenario with this policy
kindly test this policy once
check once with this policy
do one test with this policy
"""),
"why": L("""
what's the thinking here
what is the thinking behind that
what is the rationale
rationale?
what's your argument
explain the logic
explain the cause
what is the cause
what brings that about
where is the benefit
what is the benefit
what is the advantage
what is the disadvantage
what's the price for it
what do I sacrifice
what are we giving away
how does it come
how did that come about
on which basis
on what basis did you decide
what made you pick that
what made you choose this
for which reason
y
y?
y so
reason pls
how is it helping
"""),
"sure": L("""
is this trustworthy
how trustworthy is it
is it dependable
could you be mistaken
are you mistaken
are you guessing
is this a guess
did you make this up
are you making this up
is that a fact
is this proven
what is the evidence
give me evidence
show the evidence
is it by accident
is it an accident
was that just good luck
how firm is this
is this result stable
does this always hold
is it always like this
how often is that true
r u sure
sure?
confirm it once
is it confirmed
100% sure?
is this guaranteed
"""),
"simplify": L("""
break it down
break that down for a child
dumb it down
in layman terms
layman's terms please
use easier words
use simple english
make that easier
make it short
keep it short
too long
too much text
too much information
what are you trying to say
what are you saying
I can't make sense of it
I can't understand
not clear
it's not clear to me
unclear
make it clear
explain clearly
the gist please
what's the gist
the key point?
what is the main point
main message?
thumbs up or thumbs down
good news?
bad news?
so should I accept
final verdict?
your verdict?
cant understand
didnt understand
i didnt undrstand
explain in simple way
tell in simple words
"""),
"recap": L("""
sum up where we stand
give me an update
update me
overview of our settings
overview of the current policy
which options are active
what options have I chosen
what is configured now
what is configured
show the configuration
show me the current policy
how does my policy look
how does our current policy look
what is in my policy
what does my policy contain
describe my policy
describe the final policy
tell me about the final policy
tell me our final policy
which one is the final policy
what did we settle on
what did we decide
what have we agreed on
what is in force
has it been changed
has the policy been changed
is the new setting active
did the change go through
did it save
is it saved
what's set
whats the current policy
what all did we change
"""),
"run_summary": L("""
highlights please
key figures of this run
give me the key numbers
what came out
what came out of it
what did we learn from this run
tell me the outcome
how did it go
how did the run go
how did it end
what effect did it have
what are the effects
how strong was the effect
how much did it hurt
how big was the impact
break down the run
go through the results
go through this run with me
what does this scenario show
what can I see on the screen
what is displayed here
describe what happened
narrate the run
performance of each policy
how does each policy perform
how did every policy perform
which numbers did the policies reach
give me the comparison of all policies
compare b2 b5 b6
policies comparison please
wat happened
what has happened here
"""),
"worst_site": L("""
which site is the weakest
which site is the loser here
which site collapses
which site breaks down first
which site gets into trouble
which store has the longest queue
which one is the worst site
who has the largest backlog
who has the most open orders
who runs out first
where do we have the highest backlog
where are the most open orders
where do things go wrong
where is it critical
where is it burning
where should I act first
which site deserves attention
show me the critical site
name the worst site
most affected site?
which site is affected more
"""),
"clarify": L("""
it is complicated
complicated situation
long story
that thing there
the thing
what about the other thing
do as before
do like before
go
start it maybe
change that
adjust it
improve
more
less talk
okay but
yes but
no but
hmm i dont know
i dont know
no idea
idk
dunno
umm
er
mm
blah
xyz
abc
12
?
"""),
"sorry": L("""
that's off topic
you missed my point
you're missing it
that was not the question
answer my question
please answer properly
answer properly
that's rubbish
nonsense
that's nonsense
what a bad reply
bad bot
terrible
this is bad
this is not working
it's not working
you don't help
you are not answering
you always say the same
same answer again
i am not convinced by you
I'm disappointed
this is frustrating
not correct
incorrect
wrong
no that's wrong
"""),
"yes_offer": L("""
certainly
definitely
of course, go on
with pleasure
gladly
I'd like that
I would like that
that would be nice
that would be great
great, do it
perfect, do it
correct, do it
right, go on
carry on
go on then
make it happen
yess
yup
ya
ok go
okie
k
do it pls
proceed with that
you may
you can do that
please go ahead with it
"""),
"no_offer": L("""
not today
some other time
later
later maybe
I'll think about it
let me think about it first
I'd rather do something else
that's not needed
not necessary
no that's not necessary
stop
no stop
don't do that
please don't
leave that
nah
naah
no no
not required
"""),
"harder": L("""
repeat with a bigger disruption
repeat it, but stronger
again but stronger
again but worse
once more but harder
same scenario with higher severity
rerun with higher severity
rerun it more severely
raise the severity
let it hit harder
let it be more extreme
an extreme version please
what about an extreme event
what if it was twice as strong
what if it was double as bad
double the force
what if things got worse
suppose it was worse
suppose the event was heavier
at full strength
maximum severity
"""),
"milder": L("""
repeat with a smaller disruption
repeat it, but weaker
again but weaker
again but milder
once more but softer
same scenario with lower severity
rerun with lower severity
rerun it less severely
lower the severity
let it hit softer
a harmless version please
what about a small event
what if it was half as strong
what if it was only half as bad
half the force
what if it was not that bad
suppose it was milder
suppose the event was lighter
a small one instead
minimum severity
"""),
"mine_b6": L("""
did I improve anything
have I improved it
have I made it better
have I made it worse
is mine an improvement
is my policy an improvement over B6
was my idea good
was that a good decision
was it a good decision to change it
was the change worth it
did it pay off
does my change pay off
what is the effect of my change
what are the effects of my changes
what did the change do
what has changed for us
result of my change?
how good is my change
how good was my idea
am I better than B6
do I beat B6
does my policy beat B6
my policy against B6
mine versus B6
new policy versus old policy
old versus new
is the new one better than the old one
"""),
"need_cost": L("""
we must economise
reduce our spending
bring the spending down
keep the expenses low
expenses are too high
our bills are too high
it burns too much money
we are wasting money
stop wasting money
our boss wants to save
we have no money
money is tight
we are over budget
stay within a small budget
is there a low cost option
is there a low budget setting
an inexpensive version please
a budget version please
something more economical
economical option?
I want to pay less
make us pay less
reduce the price
get the bill down
"""),
"need_recovery": L("""
we take ages to recover
recovery takes ages
it lasts too long
the crisis lasts too long
the shortage lasts too long
make the crisis shorter
shorten the recovery
shorten the crisis
cut the recovery time
bring us back quicker
get us back sooner
get us back on our feet faster
come back faster
we need a quick recovery
quick recovery please
we want to bounce back faster
how can we bounce back faster
react faster
time matters most, be faster
be back to normal as soon as you can
"""),
"need_fill": L("""
our customers are angry
clients are complaining
clients leave us
buyers do not get their orders
orders arrive late
we ship too late
people wait too long for their goods
we cannot serve everyone
we fail to serve customers
serve more customers on time
serve customers better
make our customers happy
keep the customers happy
keep the clients happy
raise the service level
raise our service
improve our service
improve the service level
better availability please
goods must be available
"""),
"ack": L("""
I'm fine with that
no complaints
nothing against it
that's acceptable
acceptable
agreed
good point
okay I see
aha
all right then
yes makes sense
sounds logical
logical
very good
well done
good job
"""),
"help": L("""
what are you able to answer
which commands do you know
what commands can I use
show the options
options?
menu
what topics can I ask about
what do you know
what kind of questions do you answer
instructions please
"""),
"reset": L("""
put everything back
put it back to how it was
how it was before please
back to how it was
back to the start
back to normal B6
return to how it was before
restore the old policy
bring the old policy back
use the old one again
take back my changes
revert it
revert everything
erase my changes
"""),
}
