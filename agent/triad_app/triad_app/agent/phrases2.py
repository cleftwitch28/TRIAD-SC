"""Wordings for the conversational tools. TALK[kind] = (train, dev, test). Placeholders: {ev} event, {pl} place, {a} policy,
{m} measure, {n} number, {at} " at <site>" or nothing, {s1} {s2} sites."""


def L(t):
    return [x.strip() for x in t.strip().split("\n") if x.strip()]


TALK = {
"next_step": (L("""
what's the next step
What is the next step?
what next
What should I do next?
What now?
now what?
What do I do now?
How do I continue?
How do we go on from here?
Where do I start?
How should I start?
What comes next?
next
next step please
Guide me
Guide me through this
What should I try now?
Tell me what to do
What do you want me to do?
What would you do next?
ok what's next
okay and then?
and then
What else can we do?
What is left to do?
Is there anything else to do?
Give me a next step
I don't know what to do
I do not know where to go from here
I am new here, how do I begin?
Walk me through it
Lead the way
Continue
go on
proceed
Can we move on?
What is the plan?
What should be done now?
Any suggestion on how to continue?
Take me further
Suggest what I should do
What do you propose we do?
I have prepared the company. What now?
I ran it, what should I do now?
I changed the policy, what next?
We have seen the disruption, now what?
what to do
what should i ask you now
"""), L("""
What should be my next move?
How do we proceed?
So what do we do now?
Which step follows?
I'm stuck, what now?
What would be useful to do at this point?
"""), L("""
Which step comes after this?
What do you think I should do from here?
Okay, what's the following step?
How can I carry on?
What is there to do now?
Show me how to go on
""")),
"cope": (L("""
okay so the final policy is able to overcome this
So the final policy is able to overcome this?
Is the final policy able to overcome this?
Can the policy overcome this?
Can this policy handle it?
Can it handle this disruption?
Does the policy survive this?
Will we survive this?
Will this policy work?
Does this policy work here?
Is this policy good enough?
Is the policy strong enough for this?
Can we cope with this?
Does it cope with the disruption?
So we are safe with this policy?
Are we safe?
Are we protected?
Will the policy protect us?
Does the policy solve the problem?
Is the problem solved with this policy?
Did the policy fix it?
Did it work?
Does it recover?
Do we recover?
Do we ever recover from this?
When will we recover?
When are we back to normal?
How long until things are normal again?
How long does the recovery take?
Will customers get their goods again?
Can the chain get through this?
Does the chain hold?
Will it hold up?
How well does this policy handle the disruption?
How does the final policy perform?
How good is this policy?
How good is the final policy in a crisis?
Is the suggested policy able to deal with this?
So it can deal with this event?
Then the current policy is enough?
ok so this policy can manage the disruption
so with this policy we are fine
the policy will get us through this right
Would this policy have saved us?
Can I rely on this policy?
Is this policy robust?
Test how robust the policy is
How resilient are we with this policy?
Are we resilient now?
Does the new policy hold in a disruption?
Will the change help us in a disruption?
is it enough
"""), L("""
So is this policy capable of dealing with the disruption?
Do we make it through?
Will things be okay with the current policy?
Is the final policy sufficient here?
How quickly are we back on our feet?
Does our policy stand up to this?
the policy can beat this disruption then
"""), L("""
Is our final policy a match for this disruption?
Are we going to be alright with it?
Would the current policy get us out of this trouble?
How soon does the chain return to normal?
Does the policy stay strong under this pressure?
so the policy manages to get over this
Can we get past this with the chosen policy?
""")),
"cope_p": (L("""
Can {a} handle this?
Can {a} overcome this?
Does {a} survive the disruption?
How well does {a} cope?
Is {a} able to deal with this?
Is {a} good enough here?
How robust is {a}?
Will {a} get us through this?
When do we recover with {a}?
How long does {a} need to recover?
Does {a} recover?
so {a} can overcome this
What if we had used {a}, would we be fine?
How resilient is {a}?
Can I rely on {a}?
Would {a} be enough?
How does {a} do in a crisis?
Are we safe with {a}?
"""), L("""
Does {a} hold up?
Is {a} strong enough for this event?
Could {a} manage a shock like this?
"""), L("""
Would {a} pull us through?
Is {a} up to the job?
How does {a} stand up to a disruption?
""")),
"runany": (L("""
Run a test scenario
Run a test disruption
Run a scenario
Run any disruption
Run something
Run an example
Show me an example
Show me a disruption
Simulate something
Simulate a disruption
Simulate any event
Start a simulation
Start a test
Do a test run
Do a simulation
Give me a scenario
Pick a scenario for me
Choose a disruption and run it
You choose the event
You pick one
Surprise me with a disruption
Try some disruption
Test the network
Let me see a disruption
Can you run a simulation?
Can you create a disruption?
Can you test it on something?
Run another one
Run another scenario
Try another disruption
Try a different event
Another example please
one more scenario
a different disruption
Let us test something else
run a random scenario
random disruption please
Make something happen
Break something
Shock the network
What happens when something goes wrong?
Show me what happens in a crisis
"""), L("""
Launch a sample disruption
Could you play out a random event?
Do another simulation
Let me watch a crisis
Pick any event and simulate it
"""), L("""
Set off some disruption for me
Can you demonstrate a disruption?
Play a further scenario
Go with an event of your choice
I'd like to see a sample scenario
""")),
"runcope": (L("""
ok run a test scenario with this policy
Run a test scenario with this policy
Run a scenario with this policy
Run a scenario with my policy
Run a simulation with the current policy
Run a disruption with the new policy
Test this policy
Test my policy
Test the final policy
Test the policy in a scenario
Test this policy on a disruption
Test it on a disruption
Try this policy in a disruption
Try my policy on some event
Try it out
Try the final policy on a disruption
Simulate this policy
Simulate a disruption with this policy
Simulate a crisis with my settings
Show me how this policy behaves in a disruption
Show me this policy in action
Let me see this policy at work
See how the new policy reacts to a disruption
Check this policy with a scenario
Check the policy against a disruption
Put this policy to the test
Put my policy under stress
Stress test the policy
stress test it
Stress test this policy please
Now run it with this policy
okay now test it
ok test this one
Can you test this policy on a scenario?
Can we try this policy in a simulation?
Verify the policy with a test run
Prove that this policy works
Prove it
Run a test with the suggested policy
Run a trial with these settings
Do a trial run of this policy
Challenge this policy with a disruption
Use this policy in a simulated disruption
Apply a disruption to this policy
"""), L("""
Give this policy a try in a simulation
Let's see the final policy face a disruption
Carry out a test with the policy we have now
Run an experiment with this policy
Expose the policy to a crisis
Could you trial the current policy?
"""), L("""
Throw a disruption at this policy
Run a check of the chosen policy in a simulated crisis
Let me see how our policy does in a test
Execute a scenario using this policy
Try out the policy we settled on
please do a test with the final policy
""")),
"run_ev": (L("""
Run a {ev}
Simulate a {ev}
Show me a {ev}
What happens in a {ev}?
What if there is a {ev}?
What if a {ev} comes?
Try a {ev}
Give me a {ev}
Let us see a {ev}
Imagine a {ev}
Can you simulate a {ev}?
a {ev} please
Run a {ev} somewhere
A {ev} anywhere
Suppose we face a {ev}
Start a {ev}
How would a {ev} look?
What about a {ev}?
"""), L("""
Play out a {ev}
I want to test a {ev}
Could we look at a {ev}?
"""), L("""
Stage a {ev}
How bad would a {ev} be?
Let a {ev} happen
""")),
"runcope_ev": (L("""
Run a {ev} with this policy
Test this policy with a {ev}
Can this policy handle a {ev}?
Can my policy survive a {ev}?
Does the policy survive a {ev}?
Will we survive a {ev}?
Try this policy in a {ev}
How does the final policy do in a {ev}?
Is the policy ready for a {ev}?
Are we safe in a {ev}?
Simulate a {ev} with my policy
What would a {ev} do to this policy?
Stress test the policy with a {ev}
Is this policy able to overcome a {ev}?
Would our policy cope with a {ev}?
Check the policy against a {ev}
"""), L("""
Does the current policy get through a {ev}?
Put the policy through a {ev}
Could we handle a {ev} with these settings?
"""), L("""
Is our policy strong enough for a {ev}?
See whether the policy withstands a {ev}
How well prepared is this policy for a {ev}?
""")),
"run_pl": (L("""
Run a disruption at {pl}
What if something happens in {pl}?
Hit {pl}
Simulate trouble in {pl}
What if {pl} goes down?
What happens if we lose {pl}?
Disrupt {pl}
Something goes wrong at {pl}
Show me a problem at {pl}
What if {pl} is blocked?
What if {pl} is hit?
Test a crisis in {pl}
Shut down {pl}
How bad is it if {pl} fails?
Run any event at {pl}
What if we cannot use {pl}?
"""), L("""
Take out {pl} and show me the effect
Suppose {pl} is not available
Simulate an incident at {pl}
"""), L("""
What if {pl} is knocked out?
Create some trouble at {pl}
Imagine {pl} stops working
""")),
"why": (L("""
Why?
why
But why?
why so
Why is that?
Why do you say that?
Why do you think so?
Why would that happen?
Why does that help?
Why is it better?
Why is it worse?
Why does the cost go up?
Why does it recover sooner?
Why this one?
Why did you choose that?
Why did you suggest this?
What is the reason?
What's the reason for that?
Give me the reason
Explain why
Explain your reasoning
Explain your suggestion
Explain the result
How did you come to that?
On what grounds?
What makes you say that?
What makes it better?
Justify that
Justify your choice
Tell me why
Where does that come from?
What causes this?
What is behind this?
How does that make sense?
I don't see why
Why should I do that?
Why should I believe that it helps?
What is the logic?
What's the logic behind it?
"""), L("""
Can you tell me the reason?
What leads you to that?
Why would I want that?
What explains this result?
"""), L("""
What is your reasoning?
Why does it turn out like that?
What's driving this?
How do you explain that?
""")),
"sure": (L("""
Are you sure?
are you sure about this
Is that certain?
How sure are you?
How certain is that?
How confident are you?
Can I trust this?
Can I trust that result?
Is this reliable?
How reliable is this?
Is this correct?
Is that right?
Is that true?
Really?
Seriously?
Are these numbers real?
Are the numbers exact?
Could this be luck?
Could it be chance?
Is it significant?
Is the difference significant?
Is it statistically significant?
How many tests did you do?
How many scenarios did you use?
How do you know?
How do you know that?
Did you check it?
Did you verify that?
What if you are wrong?
Might you be wrong?
I doubt that
I am not sure I believe that
Can you prove that number?
How solid is this?
Is one run enough?
"""), L("""
How much can I rely on that answer?
Is there any doubt?
Have you double checked?
Are you certain?
"""), L("""
Do you stand by that?
What's the confidence in this?
Could the result be a coincidence?
Is it a safe conclusion?
""")),
"simplify": (L("""
Explain it simply
Say it simply
Say that in simple words
In simple words please
Make it simpler
Simpler please
Too complicated
That is too technical
I don't understand
I do not understand this
I didn't get that
i dont get it
What does that mean?
What does this mean for me?
What does it mean in practice?
Meaning?
meaning
What do you mean?
Explain like I am five
Explain it to a beginner
Explain it to my manager
Can you say it shorter?
Shorter please
In short?
In one sentence?
Give me the bottom line
Bottom line?
What is the conclusion?
So what is the conclusion?
So is it good or bad?
Good or bad?
Is that good?
Is this good or bad for us?
Just tell me if it is good
Just yes or no
Forget the numbers, is it worth it?
Too many numbers
Sum that up
Put it in plain language
Rephrase that
Say that again
Can you repeat that in other words?
I am confused
This is confusing
"""), L("""
Could you put that more simply?
What does all this tell me?
Can you break it down for me?
I can't follow, easier please
So good news or bad news?
"""), L("""
Say it so that anyone understands
What's the takeaway?
Can you word that more easily?
I'm not following
Is it positive or negative for us?
""")),
"recap": (L("""
What is my current policy?
Which policy is in use?
Which policy are we using now?
What policy do we have now?
What is the final policy?
Show me the final policy
What is the final policy now?
Tell me the current settings
What are my settings?
What settings do we have now?
What did I change?
What have I changed?
What changes did we make?
Which changes are active?
Summarise my changes
What have we done so far?
What did we do so far?
Summary so far
Where are we now?
Where do we stand?
What is the status?
Status
status please
Recap
Give me a recap
Summarise our chat
Summarise the session
Remind me what we did
What is active now?
Is my change active?
Did you apply it?
Was the change applied?
Is it applied?
Am I using my policy or B6?
What is the current state?
Which scenario is loaded?
What are we looking at?
"""), L("""
Can you sum up where we are?
Which settings are in place?
What does our policy look like now?
Tell me which policy is active
"""), L("""
Bring me up to date
What's the policy at present?
List the changes I made
Has my change been put in place?
""")),
"run_summary": (L("""
What happened?
What happened in this run?
What happened in the scenario?
Summarise this run
Summarise the run
Summarise the scenario
Summarise the disruption
Give me an overview of this run
Tell me about this run
Tell me about this disruption
Tell me about the event
What are the results of this run?
Show me the results
What is the result?
What was the outcome?
What was the impact?
What is the impact of this disruption?
How bad is it?
How bad was it?
How bad is this disruption?
What is the damage?
What does this disruption do to us?
What is going on?
What is happening here?
Explain this scenario
Explain this run
Describe the situation
Compare all policies
Compare all the policies
Compare the policies
Show me all policies
How did all policies do?
How did the policies do?
Give me the facts of this run
Main numbers of this run please
What do I see here?
Report on this run
"""), L("""
Can you give me the highlights of this run?
How severe was the effect on us?
What came out of the simulation?
How do the policies compare overall?
"""), L("""
Walk me through what the disruption did
What were the consequences?
Outline the results for each policy
What did the simulation show?
""")),
"worst_site": (L("""
Which site is hit hardest?
Which site is worst?
Which site has the biggest problem?
Which site has the most backlog?
Which site suffers the most?
Which of our sites is in trouble?
Where is the problem?
Where is the bottleneck?
What is the bottleneck?
Where is the weak point?
What is our weakest link?
What is the weakest site?
Where do we lose the most?
Where are the shortages?
Where does it hurt most?
Who is affected the most?
Which location is most affected?
Which site needs help?
Where should I look first?
Which warehouse runs out?
Which site runs out of stock?
Most critical site?
"""), L("""
Where is the pressure highest?
Which site struggles the most?
What part of the chain is the weakest?
"""), L("""
Which site takes the biggest blow?
Where is the backlog largest?
Which location should worry me?
""")),
"value": (L("""
What is the {m}?
What is the {m} now?
What is our {m}?
How high is the {m}?
How much is the {m}?
Tell me the {m}
Show me the {m}
Give me the {m}
{m}?
And the {m}?
What {m} do we get?
What {m} do we have with this policy?
What is the {m} with the final policy?
What is the {m} of the current policy?
Current {m}?
Thank you, and the {m}?
Which {m} does this policy give?
"""), L("""
What's the {m} under the policy we use?
Can you tell me the {m}?
How does the {m} look?
"""), L("""
What {m} should I expect?
I'd like to know the {m}
How is our {m} doing?
""")),
"value_p": (L("""
What is the {m} of {a}?
What is the {m} with {a}?
What is the {m} under {a}?
How high is the {m} with {a}?
Tell me the {m} of {a}
{m} of {a}?
{m} for {a}
Give me the {m} for {a}
What {m} does {a} give?
Show {m} under {a}
And {a}, what {m}?
"""), L("""
What {m} do we get from {a}?
How is the {m} with {a}?
"""), L("""
What would the {m} be with {a}?
Can I see the {m} for {a}?
""")),
"num_up": (L("""
Raise the stock{at} by {n}%
Raise stock targets{at} by {n} percent
Increase stock{at} by {n}%
Increase the inventory{at} by {n} percent
{n}% more stock{at}
Add {n}% stock{at}
Hold {n}% more{at}
Make the stock{at} {n}% higher
Stock{at} up {n}%
Order up to {n}% more{at}
Can we have {n} percent more safety stock{at}?
I want {n}% more inventory{at}
What if we held {n}% more stock{at}?
What happens with {n}% more stock{at}?
Push stock levels{at} up by {n}%
"""), L("""
Let's go {n}% higher on stock{at}
Try a {n}% increase of inventory{at}
"""), L("""
Lift the inventory{at} by {n}%
Give us {n}% extra stock{at}
""")),
"num_down": (L("""
Reduce the stock{at} by {n}%
Lower stock targets{at} by {n} percent
Decrease stock{at} by {n}%
Cut the inventory{at} by {n} percent
{n}% less stock{at}
Take {n}% off the stock{at}
Hold {n}% less{at}
Make the stock{at} {n}% lower
Stock{at} down {n}%
Can we have {n} percent less safety stock{at}?
I want {n}% less inventory{at}
What if we held {n}% less stock{at}?
What happens with {n}% less stock{at}?
Bring stock levels{at} down by {n}%
Trim stock{at} by {n}%
"""), L("""
Let's go {n}% lower on stock{at}
Try a {n}% reduction of inventory{at}
"""), L("""
Drop the inventory{at} by {n}%
Shave {n}% off our stock{at}
""")),
"set_w": (L("""
Set the warning order size to {n}
Set warning size to {n}
Change the warning order size to {n}
Warning order size {n}
Use a warning order size of {n}
Make the warning order {n}
Put the warning size at {n}
I want the warning order size at {n}
Try {n} for the warning order size
Let the warning orders be {n}
warning = {n}
What if the warning order size was {n}?
Turn the warning setting to {n}
"""), L("""
Adjust the warning order size to {n}
Let's use {n} as warning size
"""), L("""
Fix the warning order size at {n}
Switch the warning orders to {n}
""")),
"set_c": (L("""
Set the catch up order size to {n}
Set catch up size to {n}
Change the catch up order size to {n}
Catch up order size {n}
Use a catch up order size of {n}
Make the catch up order {n}
Put the catch up size at {n}
I want the catch-up order size at {n}
Try {n} for the catch up order size
Let the catch up orders be {n}
catch up = {n}
What if the catch up order size was {n}?
Turn the catch up setting to {n}
"""), L("""
Adjust the catch up order size to {n}
Let's use {n} as catch up size
"""), L("""
Fix the catch up order size at {n}
Switch the catch up orders to {n}
""")),
"two": (L("""
Less stock at {s1} and more at {s2}
Reduce stock at {s1} and raise it at {s2}
Move stock from {s1} to {s2}
Shift stock from {s1} to {s2}
Lower {s1}, raise {s2}
Take stock from {s1} and give it to {s2}
Cut inventory at {s1} but increase it at {s2}
{s1} has too much stock and {s2} too little
Too much stock at {s1}, not enough at {s2}
We should hold less at {s1} and more at {s2}
{s1} down, {s2} up
Transfer some stock from {s1} to {s2}
Hold fewer goods at {s1} and more at {s2}
"""), L("""
Bring stock down at {s1} and up at {s2}
Rebalance stock from {s1} towards {s2}
"""), L("""
Relocate stock from {s1} to {s2}
Trim {s1} and build up {s2}
""")),
"clarify": (L("""
do it differently
Something is off
that one
the other one
the first one
this
it
hm
hmm ok but
what about it
can you change it
change it
change something
fix it
fix this
make it good
make it right
I want something else
not like this
do something
help me with this thing
it does not look right
I have a question
Can I ask something?
look at this
you know what I mean
the usual
well
so
and
what
what?
huh?
test
asdf
???
...
make it nice
the thing from before
"""), L("""
it should be different
do that other thing
not sure
I need something
eh
"""), L("""
something like that
can you do the thing
handle it
um
that is not what I had in mind
""")),
"sorry": (L("""
You did not understand me
You don't understand
That is not what I asked
That's not what I meant
I asked something else
Wrong answer
That is wrong
You are wrong
This is useless
You are useless
You are not helpful
That did not help
Not helpful
That does not answer my question
You did not answer my question
This bot is bad
Bad answer
You keep saying the same thing
Stop repeating yourself
I am not satisfied
I am not happy with this answer
You are dumb
This makes no sense
Why can't you answer?
You got it wrong
Try again
"""), L("""
That misses the point
You misunderstood
I expected a better answer
"""), L("""
That was no help at all
You're not getting it
This isn't what I wanted to know
""")),
"yes_offer": (L("""
Yes
yes please
yes do that
Sure
ok
okay
Go ahead
Do it
Yes, go ahead
Sounds good, do it
Please do
let's do that
let's go
of course
yep
yeah
alright
fine, do that
Yes, show me
ok show me
run it
start
I agree, do it
"""), L("""
By all means
Yes, let's try that
OK, carry on with that
"""), L("""
Absolutely, go for it
Sure, why not
Right, do that
""")),
"no_offer": (L("""
No
no thanks
not now
No, something else
not that
I don't want that
Skip that
rather not
no, leave it
maybe later
nope
no need
Not interested
let us not
"""), L("""
I'd prefer not to
Another time
"""), L("""
No, let's skip it
Not at the moment
""")),
}

MORE = {                                                    # a second round of everyday wordings, training only
"next_step": """
Where do I begin?
Tell me where to begin
How do I get going?
Company is loaded, what do I do now?
I loaded the data, now what?
All set, what now?
ready, what now
what do you advise me to do now
What would you do in my place?
What would you do in this case?
How do I deal with this situation?
How should we react to this?
What action should we take?
What is the smart move now?
Any ideas?
Do you have an idea?
Got any tips?
Can you help me decide what to do?
which button next
I'm done with this, what follows?
what other things can we try
How can we improve?
What can be improved?
Where can we do better?
""",
"cope": """
So did we make it?
Did we survive it?
Did we get through?
Are we okay?
Is everything fine again?
Does it bounce back?
Do we bounce back?
Do we get back to normal?
Will it go back to normal at some point?
Can our policy handle this?
Can our policy survive this?
Can your policy handle that?
Does my policy handle this?
Does my policy survive?
Does our policy survive the disruption?
Can B6 and our settings beat this?
The policy holds, right?
So the policy won?
Did the policy win?
Did the policy do its job?
Does it do the job?
Will it manage?
Would it survive a disaster?
Would it handle a crisis?
Would it hold in a real disruption?
How strong is this policy?
How strong is the policy against disruptions?
How good is the suggested policy against trouble?
How safe is the suggested policy?
How safe are we now?
Is my version strong enough?
Is it good enough for this?
Is it any good in a disruption?
Is that result okay for us?
Is this a good result for the policy?
Are we doing well in this run?
the final policy fixes this correct
does the solution work
is the solution working
""",
"runany": """
Give me a demo
Demo please
Demonstrate it
Show me how it works in a disruption
Show it working
Show me it in action
Let me see it in action
I want to see a disruption
I want to see a crisis
I want to see something happen
Let us see some trouble
Simulate any disaster
Simulate a disaster
Cause a disaster
Any disaster will do
Just run anything
Just show me something
Then show me an example
new scenario
new disruption please
next scenario
next disruption
again with another event
again but another place
""",
"runcope": """
Test what I made
Test what we have now
Stress test what we have
Stress test my settings
Try my settings on a disaster
Try this on some disaster
Try it on a disruption first
Try it in a scenario before I decide
Test the change in a scenario first
Let me see it tested first
Show me my policy in a crisis
Run it with my changes
Run a check with the current settings
Run a scenario with the settings we have
Now run a disruption with my changes
Do a test with the policy we have now
See if it holds in a crisis
Let's check if the policy really works
""",
"run_ev": """
Can we see a {ev}?
Can it be a {ev} this time?
Can we also have a {ev}?
Now a {ev}
{ev}
Do a {ev} next
I am worried about a {ev}
Thank you. Now a {ev} please
""",
"runcope_ev": """
Will it hold in a {ev}?
Can it deal with a {ev}?
Can it survive a {ev}?
Would it survive a {ev}?
Does it work in a {ev}?
What does my policy do in a {ev}?
Try my settings in a {ev}
Try my changes against a {ev}
Run a {ev} with the current settings
""",
"run_pl": """
Hit {pl} with something
Hit {pl} with any disruption
Give {pl} a problem
Let something happen to {pl}
Attack {pl} with some event
Any trouble at {pl}
What if we lose {pl} for a while?
Test what happens when {pl} is out
""",
"why": """
How come?
how so
How is that possible?
What is the reason behind this?
Reason?
Based on what?
What is that based on?
Convince me
Try to convince me
Persuade me
What are the arguments?
What speaks for it?
What is the catch?
What is the downside?
What are the downsides?
What do we lose with it?
What do I give up?
What am I paying for?
Where is the drawback?
What's in it for us?
Why is this good for us?
Why would it be cheaper?
How does it help us?
""",
"sure": """
U sure?
You sure about it?
Sure about that?
Positive?
Is that really true?
Is it really so?
Is it really better?
Is it really the best?
Can I count on that?
Can I believe these numbers?
Do you have proof?
Show me proof
Where is the evidence?
Is this just by chance?
Is it just random?
How accurate is this?
How accurate are these numbers?
""",
"simplify": """
In plain English please
Plain English
In easy words
In normal words please
Without the jargon
Less technical please
I am lost
You lost me
I have no idea what this means
I don't follow
That was too long
Long story short?
What is it telling me?
So what?
So what does it say?
So should we do it?
Should I do it or not?
Should I accept it?
Should I apply it?
Is it a good idea or not?
Is it worth doing?
Would you do it?
Do it or not?
Tell me if it is good or bad
Only tell me if I should do it
""",
"recap": """
Which policy am I using?
Which policy am I on right now?
What policy am I on?
What policy is running at the moment?
What policy is set right now?
What have I set?
What have I done to the policy?
What have I changed until now?
What did I do to B6?
Remind me of the settings
Remind me of my changes
Remind me where we are
Where are we in this?
What was my last change?
Show me my changes
Show me my settings
Show my current settings
How is my policy set?
How is the policy set right now?
What is different from B6 now?
What is on right now?
""",
"run_summary": """
What just happened?
What did just happen here?
What was that?
Tell me what happened
Give me the short version of what happened
Short version of this run?
Quick summary of the run
Quick overview
How serious is it?
How serious is this disruption?
How severe is it?
How big is the damage?
How much damage did it do?
Is it a big problem?
What are we facing?
What am I seeing?
What am I looking at here?
B2 versus B5 versus B6
B2, B5 and B6 compared
All policies next to each other
All three policies please
Put all the policies side by side
Results for every policy
How did everyone do?
""",
"worst_site": """
Who is hit the most?
Who is hit hardest here?
Who suffers most?
Who gets the least?
Which place is hit most?
Which place has it worst?
Which plant is in the most trouble?
Which shop runs dry?
Where is the biggest gap?
Where is the largest shortage?
Where do the customers wait the longest?
Where are goods missing?
Where is it worst?
""",
"value": """
What does this disruption cost us in {m}?
How much {m} do we have?
How much {m} is there?
And what about the {m}?
What about {m} now?
Thanks, and what about the {m}?
Thank you, but what is the {m}?
What is the {m} in this run?
What is the {m} right now?
{m} please
{m} in this run?
How bad is the {m}?
""",
"value_p": """
Average {m} of {a}?
{a} {m}?
How is {a} on {m}?
And with {a}, the {m}?
What is the {m} if we use {a}?
""",
"num_up": """
Bump the stock{at} up by {n}%
Bump up inventory{at} by {n} percent
Put {n}% on top of the stock{at}
Plus {n}% stock{at}
{n} percent more goods{at}
{n}% higher stock{at}
Boost stock{at} by {n} percent
Grow the buffer{at} by {n}%
""",
"num_down": """
Slash the stock{at} by {n}%
Minus {n}% stock{at}
{n} percent fewer goods{at}
{n}% lower stock{at}
Shrink the buffer{at} by {n}%
Drop stock{at} {n} percent
Cut {n} percent of the stock{at}
""",
"set_w": """
Make the warning {n}
Warning at {n}
Warning orders at {n} please
Put warning at {n}
Let warning be {n}
""",
"set_c": """
Make catch up {n}
Catch up at {n}
Catch up orders at {n} please
Put catch-up at {n}
Let catch up be {n}
""",
"two": """
Less in {s1}, more in {s2}
Less stock in {s1} but more in {s2}
Fewer goods in {s1} and more goods in {s2}
{s1} should hold less and {s2} more
Give some of the stock of {s1} to {s2}
Move goods from {s1} to {s2}
Send the extra stock of {s1} to {s2}
""",
"clarify": """
its hard to say
it's difficult
it depends
maybe
do the thing
do that
hmm
ehm
uh
well well
I am thinking
let me think
wait
hold on
one moment
interesting but no
can you do more
better
more details about the thing
""",
"sorry": """
You didn't get me
you dont get it
You didn't understand
That is not my question
Not my question
I meant something else
No, I meant something different
Not what I wanted
This does not help me
Come on
Are you broken?
You are not listening
""",
"yes_offer": """
yes go on
Sure go ahead
Yes, let's see
okay let me see
ok let's see it
Show me then
That's fine, go on
good idea, do it
yes why not
""",
"no_offer": """
No, I want something else
Something different please
no that's not what I want
I would like something else
don't
""",
}
for _k, _v in MORE.items():
    TALK[_k][0].extend(L(_v))
TALK.update({                                               # follow-ups that change the last test, or replay the run
"num_follow": (L("""
Make it {n}%
Make it {n} percent instead
{n}% instead
{n} percent instead
Try {n}%
Try {n} percent instead
What about {n}%?
And with {n}%?
Rather {n}%
Better {n} percent
Do {n}%
Change it to {n}%
Use {n} percent
How about {n}%
"""), L("""
I'd prefer {n}%
Go for {n} percent
"""), L("""
Let us take {n}%
Could it be {n} percent?
""")),
"site_follow": (L("""
Only at {s1}
Only in {s1}
Just at {s1}
Just in {s1}
And only at {s1}?
And if we do it only at {s1}?
What if we only do that at {s1}?
Do that only for {s1}
Only for {s1} please
Not everywhere, only at {s1}
Limit it to {s1}
Same but only at {s1}
At {s1} only
"""), L("""
Restrict it to {s1}
Do this for {s1} alone
"""), L("""
Keep it to {s1}
Apply that idea to {s1} only
""")),
"harder": (L("""
Make the disruption stronger
Try the same with a stronger event
Try a stronger hit
The same but worse
Same event but worse
Same event but more severe
What if it was worse?
What if it had been much worse?
What if it was more severe?
What if the event were stronger?
Make it worse
Make it more severe
A more severe one
Hit it harder
Increase the severity
Turn up the severity
Worst case please
What is the worst case?
Show me the worst case
And in a more serious case?
"""), L("""
Repeat it with a heavier disruption
What would a more extreme case look like?
"""), L("""
Rerun it with more force
How about a more brutal version?
""")),
"milder": (L("""
Make the disruption weaker
Try the same with a weaker event
Same event but less severe
Same but not so bad
What if it was less severe?
What if it was milder?
What if the event were smaller?
Make it less severe
A less severe one
Decrease the severity
Turn down the severity
Try a mild version
And in a mild case?
Best case please
"""), L("""
Repeat it with a lighter disruption
What if it had not been so strong?
"""), L("""
Rerun it with less force
How about a gentle version?
""")),
"mine_b6": (L("""
Is my policy better than B6?
Is my version better?
Is my version better than before?
Is it better than before?
Is it better now?
Did it get better?
Did my change help?
Did the change help?
Was my change a good idea?
Was it a good change?
What did my change bring?
What did I gain?
What did I gain and lose?
What do I gain and what do I lose with my policy?
What did we win with the change?
What did we lose with the change?
What is the difference to B6?
What is the difference now?
How do I compare to B6?
How does my policy compare with B6?
How much more do I pay than with B6?
How much more expensive is it now?
How much do I save now?
Was it worth it?
Compare my policy with the original
Compare before and after
Before and after?
"""), L("""
Have I improved the policy?
What has my change done for us?
What are the gains and losses of my version?
"""), L("""
Is what I built an improvement?
Did I make things better or worse?
What came out of my change?
""")),
"need_cost": (L("""
We need to save money
We have to cut costs
It is too expensive
This is too expensive
Costs are too high
We spend too much
We cannot afford this
Our budget is small
Can we save something?
Can we do this for less money?
Is there something cheaper?
Is there a cheaper way?
Anything cheaper?
How can we save money?
How do we get the cost down?
I want lower costs
Thanks, but it must be cheaper
"""), L("""
The spending has to go down
Isn't there a more affordable option?
"""), L("""
Our expenses should shrink
Can we get by with less money?
""")),
"need_recovery": (L("""
We need to recover sooner
It takes too long
It takes too long to recover
Recovery is too slow
We are too slow
This is too slow
We must be back to normal sooner
I want to be back to normal earlier
Can we get back to normal faster?
How can we recover faster?
How do we get back on track sooner?
Speed up the recovery
Is there something faster?
We lose too much time
"""), L("""
The recovery drags on too long
Can't we be done with it earlier?
"""), L("""
We should be up and running sooner
Shorten the time until we are normal again
""")),
"need_fill": (L("""
Customers must get their goods
Customers are unhappy
Our customers complain
Customers have to wait too long
We lose customers
We are losing customers
We deliver too late
Too many late deliveries
Our service is bad
Our service must get better
I only care about the customers
I only care that customers are served
Deliveries should be on time
We want happy customers
How can we serve customers better?
We need better service
"""), L("""
Our clients should not have to wait
I want more orders delivered on time
"""), L("""
The clients are angry about delays
Improve the delivery to our customers
""")),
})

EVSYN = {"earthquake": ["quake", "strong earthquake", "tremor"], "flood": ["flooding", "big flood"], "cyclone": ["hurricane", "storm", "typhoon"], "attack": ["missile attack", "drone attack"],
         "conflict": ["war", "armed conflict"], "port_congestion": ["port strike", "congested port"], "demand_surge": ["demand spike", "sudden jump in demand", "surge in demand"]}
