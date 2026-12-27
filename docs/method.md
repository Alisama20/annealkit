# How it works

- [The problem](#the-problem)
- [The rule of Metropolis](#the-rule-of-metropolis)
- [When the way back is not equal](#when-the-way-back-is-not-equal)
- [Annealing](#annealing)
- [A tour is a piece of matter](#a-tour-is-a-piece-of-matter)
- [The temperatures](#the-temperatures)
- [A team of copies](#a-team-of-copies)
- [The moves of a tour](#the-moves-of-a-tour)
- [Routes of vehicles](#routes-of-vehicles)
- [A workshop](#a-workshop)
- [Pieces of a plate](#pieces-of-a-plate)
- [Which experiments to do](#which-experiments-to-do)
- [A walk without a temperature](#a-walk-without-a-temperature)
- [A pulse of radar](#a-pulse-of-radar)
- [Numbers, options and limits](#numbers-options-and-limits)
- [A model for slow costs](#a-model-for-slow-costs)
- [Several costs](#several-costs)
- [The errors](#the-errors)
- [The theory](#the-theory)
- [The shortest tour of many places](#the-shortest-tour-of-many-places)
- [References](#references)

## The problem

There is a set of states $x$, that is finite but very large, and each one has a cost $C(x)$. We want the one with the lowest cost. For a tour of $N$ places, a state is an order, and the cost is its length:

```math
C(x) = \sum_{i=1}^{N} d_{x_i x_{i+1}}, \qquad x_{N+1} = x_1.
```

There are $(N-1)!/2$ different tours. With 100 places they are $5 \times 10^{155}$, so nobody can try all of them.

## The rule of Metropolis

Instead of trying all the states, visit each one with the probability of Boltzmann at a temperature $T$:

```math
p(x) = \frac{e^{-C(x)/T}}{Z}, \qquad Z = \sum_x e^{-C(x)/T}.
```

At a high temperature all the states are equally probable. At a very low one only the best state is. The difficulty is $Z$: it is a sum over all the states, and we do not know it.

Metropolis and others [1] found how to do it without $Z$. From the state $x$, propose a small change to $y$, with a probability $q(x \to y)$. Accept it with the probability

```math
a(x \to y) = \min\left(1,\; e^{-[C(y) - C(x)]/T}\right),
```

and if it is not accepted, stay in $x$. It works for three reasons.

**1. The probability of Boltzmann does not change.** Imagine many walkers, distributed as $p(x)$. In one step the ones that go from $x$ to $y$ are $`p(x)\, q(x \to y)\, a(x \to y)`$. If the proposals are symmetric, $q(x \to y) = q(y \to x)$, then

```math
p(x)\, a(x \to y) = \frac{1}{Z} \min\left(e^{-C(x)/T},\, e^{-C(y)/T}\right) = p(y)\, a(y \to x).
```

For each two states, the same number go in each direction. This is called detailed balance. So the distribution stays the same, and $Z$ is not necessary, because only the ratio of two probabilities appears.

**2. It arrives there from any state.** If the moves can go from any state to any other one in some steps, and sometimes a walker stays where it is, there is only one distribution that does not change, and all the walks go to it. For tours it is true: with turns of pieces of two places you can put any order.

**3. A mean over the walk is a mean over $p$.** This is the ergodic theorem. After enough steps, the mean of the cost in the walk is the mean of the distribution.

Some details that are easy to do wrong:

- A step that is rejected is also a step. The state counts again in the means. Without it the distribution is another one.
- Only the change of the cost is necessary, not the cost. To turn around a piece of a tour changes two roads, with one place or with a thousand in it.
- The law is for the *proposals* too. If they are not symmetric, the rule has to know it. This is the next section.

The tests of the package compare the walk with all the states of small problems, one by one.

## When the way back is not equal

If the proposals are not symmetric, Hastings [2] corrected the rule:

```math
a(x \to y) = \min\left(1,\; \frac{q(y \to x)}{q(x \to y)}\, e^{-[C(y) - C(x)]/T}\right).
```

The first ratio is the function `odds` of `Moves`. If a move and its way back are proposed equally, it is 1, and you do not have to write it.

## Annealing

At a low temperature the walk visits the best states, but it needs a very long time to go from a good state to another one, because there are bad states between them. At a high temperature it goes everywhere, but the states are bad. So begin hot and cool slowly [3]: this is what a smith does with a piece of steel.

Hajek [4] proved when it finds the best state with probability 1. Let $d$ be the depth of the deepest valley that is not the best one. With the temperatures

```math
T_k = \frac{c}{\ln(k + 1)}
```

in the step $k$, it is true if $c \geq d$, and false if $`c < d`$. This cooling is too slow for real problems. To divide the temperature by two, the number of steps has to be squared. So everybody cools faster, and there is no proof. In exchange you can do several runs and compare them.

## A tour is a piece of matter

With the probability of Boltzmann, a problem of optimisation is the same as a problem of statistical physics:

| Physics | Optimisation |
|---|---|
| microscopic state | a tour |
| energy | its length |
| temperature | how much longer a tour can be |
| ground state | the shortest tour |
| freezing slowly | finding a good tour |
| glass | a tour that is not the best one, and cannot improve |

This is not only a comparison. All the tools of physics are now useful. From $\ln Z$ come the mean cost, the specific heat and the entropy:

```math
\langle C \rangle = -\frac{\partial \ln Z}{\partial (1/T)}, \qquad c = \frac{d\langle C \rangle}{dT} = \frac{\langle C^2 \rangle - \langle C \rangle^2}{T^2}, \qquad S = \ln Z + \frac{\langle C \rangle}{T}.
```

- The **specific heat** comes from how much the cost moves up and down at one temperature. Where it is large, a small change of temperature changes the tour a lot, so there the problem is deciding.
- The **entropy** is the logarithm of how many tours it visits. With 400 places it is $\ln(399!/2) = 1994$ when it is hot. At $T\sqrt{N} = 0.5$ it is about 590, so there are still $10^{257}$ tours, and all of them are about 1.6 times longer than the best one.

**The units.** The distance between neighbours is about $1/\sqrt{N}$ in a square of side 1. So the length grows as $\sqrt{N}$ and the interesting temperatures are about $1/\sqrt{N}$. With $C/\sqrt{N}$ and $T\sqrt{N}$ the maps of any size give almost the same curve.

`equilibrium` measures the mean and the heat. It finds the entropy with an integral from the first temperature:

```math
S(T) = S(T_0) + \frac{\langle C \rangle_T}{T} - \frac{\langle C \rangle_{T_0}}{T_0} - \int_{1/T_0}^{1/T} \langle C \rangle \, d\beta.
```

The slope of $\langle C \rangle$ with $\beta = 1/T$ is minus the variance, that is known too. So in each interval it uses the trapezium and the correction $\frac{(\Delta \beta)^2}{12}(\sigma_2^2 - \sigma_1^2)$, and the error is of the fourth order.

## The temperatures

`anneal` chooses them in this way:

1. It does 1000 random moves. The first temperature is the mean of the changes that make the cost worse. So there it accepts more than half of the moves.
2. It cools quickly, with a tenth of the steps, and measures the cost and the heat. It finishes when what is left to gain, the heat multiplied by the temperature, is 0.01 % of what it has gained.
3. It begins again and does the rest of the steps between these two temperatures. The steps at each one are proportional to $c^{1/4}$.

The last number is not very important. I compared some powers in three problems, with 1024 runs in each number and only one copy. This is the mean excess over the best state, in %:

| | $c^0$ | $c^{1/4}$ | $c^{1/2}$ | $c^1$ |
|---|---|---|---|---|
| tours of 200 places | 1.01 | 1.04 | 1.05 | 1.13 |
| 30 factories | 0.32 | 0.34 | 0.34 | 0.38 |
| spin glass of 6 × 6 × 6 | 1.09 | 1.05 | 1.01 | 1.11 |

The errors are from 0.01 to 0.03, so the first three are almost equal. The important part is to begin and to finish at the right temperatures. The script is [`benchmarks/schedule.py`](../benchmarks/schedule.py).

## A team of copies

Take $M$ copies of the problem at the temperature $T$, each one in a state that has the probability of Boltzmann. Now it is a little colder, $T'$. The probability of a state $x$ changes by the factor

```math
\frac{p'(x)}{p(x)} = \frac{Z}{Z'}\, e^{-\Delta\beta\, C(x)}, \qquad \Delta\beta = \frac{1}{T'} - \frac{1}{T}.
```

So instead of waiting for the walks to find the new probability, choose the copies again. The copy $k$ appears

```math
n_k = M \frac{e^{-\Delta\beta\, C(x_k)}}{\sum_j e^{-\Delta\beta\, C(x_j)}}
```

times in the mean. The good ones appear twice or more, and the bad ones disappear. This is population annealing, of Hukushima and Iba [13]. Then each copy walks at $T'$, and the ones that were equal are different again.

$n_k$ is not a whole number. `anneal` takes one random number $u$ for all the team, and the copy $k$ appears as many times as there are whole numbers between $`u + n_1 + \dots + n_{k-1}`$ and $`u + n_1 + \dots + n_k`$. In this way it is always one of the two whole numbers that are nearest to $n_k$, and its mean is exactly $n_k$. The team is chosen again 100 times while it cools.

**Why it helps.** A walk that goes into a bad valley when it is cold cannot leave it. In a team, the copies in that valley disappear. With only one copy you find it at the end, and all the steps are lost.

**How many copies.** The copies share the steps, so with too many of them each one cools too fast. A walk alone needs a number of steps that grows with the size of the problem, and for tours, factories, jobs and a spin glass I found that one copy for each $5 N^2$ steps is a good rule, up to 32. With the 20 000 steps for each item that are the default, it is 32 copies for 100 items, 10 for 400, and 1 for more than 2000. For a workshop and for the design of experiments a team does not help so soon, and there it is one copy for each $20 N^2$ steps. In a problem of yours it is the number `alone`.

Wang, Machta and Katzgraber [14] compared it with other methods for a spin glass. Another idea is to have many temperatures at the same time and to exchange the copies. I tried it first, and with the same steps it was worse than one annealing in tours, factories and the spin glass.

## The moves of a tour

The simplest move [5] takes two roads away and turns around the piece between them. If the two places are random, most of the moves of a good tour are bad: they join places that are far. With 400 places, when it is cold it rejects more than 99 % of them. So a move of `Tour` does this:

1. Take a place $a$ at random, and one of its 6 nearest places, $b$.
2. Half of the times, turn around a piece so that $a$ and $b$ are together.
3. The other half, take the piece of one, two or three places that begins in $a$, and put it next to $b$, in one of the two directions.
4. Once in 50 times, $b$ is any place.

Bonomi and Lutton [6] had the idea of joining only near places, and Johnson and McGeoch [7] studied it in detail. With 400 places and 7 million steps in both cases, the mean of $C/\sqrt{N}$ is 0.774 with the simplest moves, and 0.748 with these ones. The best tour that I know has 0.741.

These moves are not symmetric. Perhaps $b$ is one of the 6 nearest places of $a$, but the old neighbour of $a$ is not, and then the way back is never proposed. To find the best tour this is not important. But for the equilibrium it is, so `equilibrium` uses the rule of Hastings. If $a$ leaves its old neighbour $s$ to be next to $b$, then

```math
\frac{q(y \to x)}{q(x \to y)} = \frac{r(a \to s)}{r(a \to b)}, \qquad r(a \to b) = \frac{f}{N - 1} + \frac{1 - f}{6}\,[b \text{ is one of the 6 nearest places of } a],
```

because the way back is the same move with the same $a$, that goes back to $s$. Here $f = 1/2$ is how often $b$ is any place. It has to be large: at a high temperature only these moves change something.

## Routes of vehicles

All the routes of `Routes` are one list. With $n$ places and $K$ vehicles there are $n + K - 1$ items: the places, and $K - 1$ marks that mean *go back to the depot*. So a move does not need to know if the two places are in the same route.

1. Take an item at random. Four times of five, the other one is one of its 10 nearest places. If not, it is any item.
2. With a probability of 40 %, a piece of one, two or three items goes after the other one, in one of the two directions.
3. With 30 %, the piece between them turns around. If there is a mark inside, the two routes exchange their ends.
4. With 30 %, they change their places.

A vehicle with too much load is allowed, but it has a fine: the longest distance of the map, and the same again for each time that what does not fit is as large as a mean load. It can go through these states when it is hot, and not when it is cold. A route that is longer than `longest` has a fine too. If there is a fine in the answer, there is a warning.

The cost is calculated again in each step, that is as long as the list. For 200 places it does two million steps in a second with each core.

## A workshop

Each job is a list of tasks that go one after the other, and each task needs a machine for some hours. A machine does one task at a time. The plan is to say in which order each machine does its tasks. Then each one begins as soon as its job and its machine are free:

```math
s_o = \max\left(s_{j(o)} + h_{j(o)},\; s_{m(o)} + h_{m(o)}\right),
```

where $j(o)$ is the task before $o$ in its job, and $m(o)$ the one before in its machine. The cost is when the last job ends, or the sum of the fines $`\sum_j f_j \max(0, C_j - d_j)`$ if the jobs are due at $d_j$.

**Only some moves are useful.** Begin at the end of the last job and go back. The task before was waiting for its job or for its machine, and that one for another, until one that begins at the hour zero. In this path there are no pauses, so its length is the cost. It is called the critical path. If a change does not touch it, the last job ends at the same time or later. So a move of `Workshop` does this:

1. Take one of the critical paths at random. If there are fines, begin from a job that is late, and the ones that cost more are chosen more often.
2. Take two tasks of the path that are neighbours in a machine, and change their order. Or take a task of the path to another machine that can do it.
3. If three or more tasks follow each other in the same machine, a change in the middle does not end the path earlier. So take only the first two or the last two. With fines this is not done, because the change can be good for another job.
4. One in five times, take any task to another machine. It leaves room in its old machine.

Van Laarhoven, Aarts and Lenstra [15] found that the change of two neighbours of the critical path always gives a plan that is possible. If the first one had to end before the second one for another reason, there would be another path between them with more tasks, that is longer, and this one would not be critical. If a task takes no time at all, it can fail, so the program checks it. The rule of the blocks is of Nowicki and Smutnicki [16].

**What is calculated again.** The state has a list of all the tasks where each one goes after the ones that it waits for. A change of $u$ and $v$ only moves the tasks between them in the list, and only the tasks from there to the end have a new hour. With 225 tasks a move takes about 2 µs.

This way back is not proposed equally, and the paths change with each move. So a workshop has a best plan but not an `equilibrium`.

## Pieces of a plate

The state is not where each piece is, because most of the moves would put one piece on another. It is a list of pieces, and a rule that puts them one after another. So all the states are possible, and the annealing looks for a good list.

**With any cut** the rule is to look at the lowest place where something can go, as in Burke, Kendall and Whitwell [19]. This place has a width, and a wall at each side. Of all the pieces that fit there, take the one that leaves the ground most flat: it has the same width as the place, or it ends at the same height as a wall. If some of them are equally good, it is the first one of the list. If nothing fits, the place is waste.

**With a saw** each cut goes from one side to the other, so it divides a rest into two rests. A piece in the corner of a rest needs two cuts, and there are two ways to do them. There are two rules, and the annealing chooses between them:

- Each piece of the list goes to the rest where it leaves the narrowest strip, in any of the plates that are open.
- One plate after another, and each rest takes the piece that has its width, its height or both.

The best state is not always one that comes from a rule. So the state also has answers of yes or no for each piece: to take the first one of the list and not the best one, to begin with the piece turned, and to cut the rest in the other way. About one in seven moves changes one of them, and the others change two pieces of the list or take one to another place.

**The cost** of a plan with $n$ plates is $n - 1$ and the part of the emptiest one that has pieces. If the cost was only $n$, almost no move would change it. Like this, the annealing takes the pieces away from one plate until it is empty.

The sizes are whole numbers inside, because two pieces have to end at exactly the same height. The wood that the saw takes away goes with each piece, and a plate is one cut larger, because the last piece does not need it.

In a roll with a saw the first cuts go across it. If the best plan begins with a cut along it, this is a limit.

## Which experiments to do

There are $n$ experiments and $k$ knobs. Each knob takes the values $0, 1, \dots, n - 1$, each one once. This is a Latin hypercube [17]: if in the end only one knob is important, you have tried $n$ values of it. There are $(n!)^{k-1}$ of them, and many are bad: with the same order in all the knobs, they are all in a diagonal.

The good ones have the experiments far from each other. The distance between $a$ and $b$ is

```math
d_{ab}^2 = \sum_{i=1}^{k} (x_{ai} - x_{bi})^2,
```

and we want the largest value of the smallest distance. As a cost this is not good, because most of the moves do not change it. Morris and Mitchell [18] used

```math
\phi = \sum_{a \lt b} \left(\frac{\bar{d}}{d_{ab}}\right)^{10},
```

where the pairs that are near count much more than the other ones. A move exchanges the values of two experiments in one knob. Half of the times the two values are consecutive. The state has also the table with all the distances, so a move only looks at $2(n-2)$ of them.

**To look for a record** there is another cost. All the Latin hypercubes have the same sum of distances, so if a pair is nearer another one is farther. With `apart` the program says a distance $D$, and the cost is what is missing:

```math
C = \sum_{a \lt b} \max(0,\, D - d_{ab}^2).
```

If the cost is zero, there is a design with the distance $D$. Then ask for $D + 1$. The square of what is missing works worse.

## A walk without a temperature

`walk` is another way to search, that Bošković, Brglez and Brest [20] used for the pulses. Each step looks at all the moves and does the best one, although it goes up. It keeps the names of the states where it was, and never goes to one of them again. So it goes down into a hole, sees the bottom, and it has to go out by the lowest way that is new. After 8 steps for each item it shakes the state with random moves and begins again.

The name of a state is a number of 64 bits: the sum of its items, each one multiplied by an odd number that depends on its place. Two different states have the same name once in $10^{19}$, and then the walk only loses one step.

It is good if the best state is alone. The runs that find it say how alone it is: the probability to find it is the same at any moment, as in the decay of an atom. If a part $p$ of the runs finds it in $S$ moves, one run needs $-S / \ln(1 - p)$ on average. That is how `benchmarks/pulses.py` measures it.

## A pulse of radar

The echo at a distance $k$ of the signs $s_1 \dots s_N$ and the cost are

```math
C_k = \sum_{i=1}^{N-k} s_i s_{i+k}, \qquad E = \sum_{k=1}^{K} C_k^2,
```

where $K$ is `near`, or $N - 1$ if all of them count. If one sign changes, each echo changes by $-2 s_i (s_{i+k} + s_{i-k})$. The state has the signs and also the echoes, so one move is a loop of $K$ steps and not of $N K$. With zeros at both sides of the signs the loop has no conditions, and the processor does eight steps at once.

$C_k$ is a sum of $N - k$ numbers that are 1 or -1, so it is odd if $N - k$ is odd. Then it cannot be zero, and $E$ is at least the number of echoes that are odd. In the example of the README there are six of them and the cost is 6, so there is nothing better.

With a mirror, $s_{m+l} = (-1)^l s_{m-l}$ around the middle $m$, and all the echoes with an odd $k$ are zero. There are only $(N + 1) / 2$ free signs, and one move changes two of them. Not all the best pulses have it, but many of the good ones do [21].

The time grows as a power of $N$ in the exponent, and it is not smooth: 43 signs need more moves than 50. There are only 4 best pulses of 43 signs, that are the same one from the end to the beginning or with the other sign, and of 50 signs there are 24.

## Numbers, options and limits

`minimise` is not an annealing. In a list there is always a next state, but with real numbers the question is how large a step has to be and in which direction, and that is different in each place. So it uses four methods and shares the calls between them. All of them see the variables as numbers from 0 to 1. Each new search is for the method that has used fewer calls.

**A cloud that learns the shape of the valley.** It is the method CMA-ES of N. Hansen [22]. A normal distribution has a centre $m$, a size $\sigma$ and a shape $C$. Take $\lambda$ points of it,

```math
x_k = m + \sigma y_k, \qquad y_k \sim \mathcal{N}(0, C),
```

and put them in order, from the best to the worst. The centre goes to a mean of the best half, and the shape changes to make these steps more probable the next time, and the ones of the bad points less:

```math
m \leftarrow m + \sigma \sum_{k \le \lambda / 2} w_k\, y_k, \qquad
C \leftarrow (1 - c_1 - c_\mu)\, C + c_1\, p p^T + c_\mu \sum_k w_k\, y_k y_k^T,
```

where $p$ is the way of the centre in the last steps. If these steps go all in the same direction the cloud grows, and if they cancel it gets smaller. After some time $C$ is the inverse of the second derivatives of the cost, so a long and narrow valley becomes a round one. It only uses the order of the points, and not their costs, so the cost can have jumps, and its logarithm gives the same answer.

A small cloud falls in the first hole that it finds, and a large one sees the shape of all the holes together. As in the method BIPOP [23], one search has two times more points than the last one, and other searches have a few.

**A crowd.** It is the method L-SHADE of Tanabe and Fukunaga [24]. A point goes in the direction of a good one, and it adds the difference of two other points. So the size of the steps is the one of the crowd, and nobody has to choose it. The crowd is slower than the cloud in a single valley, and better if there are many and they are not in order. It gets smaller with the time.

**Descents.** From a point, the program calculates the derivatives with small steps and goes down with SLSQP, a method of D. Kraft [25] that is in SciPy. If the cost is smooth, the first descent finds the bottom of the valley in a few calls. The other descents begin with derivatives of a tenth of the box, that do not see the small holes, and then with narrow ones. If there are whole numbers or options, seven of each ten begin near the best design, with one or two changes. With more than three of these variables it looks at some changes and goes down only from the best one.

**Whole numbers.** The variable is still real for the cloud, and the cost sees the step where it is. The danger is that the cloud gets so small that it is all in the same step, and then it cannot see the others. So the program does not let the probability of another step go below $1 / (n \lambda)$, as in the CMA-ES with margin [26]. For an option of a list there is a table with the probability of each one, that goes to what the good points have, with a minimum too.

**Limits.** If the best point is at a limit, half of the cloud is on the wrong side, and to throw these points away makes the cloud small before time. The solution is to put a price on each limit $g_i(x) \le 0$, the augmented Lagrangian [27]:

```math
C(x) + \sum_i \begin{cases}
\gamma_i\, g_i + \tfrac{1}{2} \mu_i\, g_i^2 & \text{if } \gamma_i + \mu_i\, g_i > 0 \\
-\gamma_i^2 / 2 \mu_i & \text{if not.}
\end{cases}
```

The price $\gamma_i$ goes up while the centre is outside, and down while it is inside. When it stops, the lowest point is exactly at the limit, and $\gamma_i$ says how much the cost would go down with a limit that is one unit larger. The crowd has another rule [28]: of two points, the best one is the one that goes less over the limits, and if both are inside, the one with a lower cost. At the beginning it accepts points that go a little over. The program divides each limit by its normal size, so the units do not matter.

In the answer all the limits are zero or less, and not only almost. If the program does not find such a point, it gives the nearest one, and `possible` is false.

**When to believe it.** Nobody can prove that there is nothing better without looking at all the points. If there are fewer possible values than calls, `minimise` does it, and says `sure`. If not, repeat it with another seed: the same cost two or three times is a good sign. `costs` has where each search ended. With real numbers, many equal ones are also a good sign. With pieces of a catalogue they are different, because many searches begin with a change in the best design.

## A model for slow costs

If there are 100 calls or fewer for each variable, it is worth thinking before each one. `minimise` keeps all the points $`x_i`$ that it knows, and makes a surface that goes through all of them [29, 30]:

```math
s(x) = \sum_i w_i\, |x - x_i|^3 + p(x).
```

It is what a thin elastic plate does if you hold it at some points: the smoothest surface that touches them all. The polynomial $p$ is a plane when there are few points, with the smallest parabola that is necessary, and a complete parabola when there are enough. The cost and each limit have their own surface, and all of them need only one matrix, so with 100 points it takes some thousandths of a second.

**The scale.** Some costs go from 1 to $10^{12}$, and there a smooth surface makes no sense, but the one of its logarithm does. To know which one is better, take one point out, ask the surface about it, and do it with all of them. This needs no new surface: the error of the point $i$ is $w_i / (A^{-1})_{ii}$, where $A$ is the matrix. It uses the scale that puts the points in the better order.

**Where to look.** The first calls move each variable a little, one at a time, and try the options. Then three of each four calls go to the lowest point of the surface inside a window around the best design, where the surfaces of the limits are below zero. If the call is better than all the others, the window grows by 1.6, and after two bad ones it is a half. The other call is for the rest of the box: the lowest point of the surface that is far from everything known. When the window is almost zero, that valley is finished, and it begins again in another place.

**The limits.** The best design is usually on a limit, and there an error of the surface that is very small puts it outside. So each limit has a margin. It grows to what the last call went over, and it is a half after each call that was inside.

With whole numbers and options it tries 600 changes of the best design in the surface, that are free, and calls the cost only for the best one. With `workers` it chooses some points before it has any answer: it believes what the surface says of the first one and chooses the next one. So the points depend on `workers`, and not only on the seed.

The model is only for the beginning: 20 calls for each variable, 60 if there are whole numbers or options, and never more than 500. Then there is a descent from the best design, and the four methods of above. If you give a `start` for a problem with limits and only real numbers, and there are more than 20 calls for each variable, it goes down from your design without a model, because that is faster.

## Several costs

With one cost, two designs always have an order. With two costs that is not true: a bridge can be lighter and the other one stiffer. A point $a$ beats a point $b$ if all its costs are lower or equal and one of them is lower. The *front* has the points that nobody beats, and `pareto` looks for it. It keeps all the ones that it finds, and there can be thousands.

**A new point is good if nobody beats it.** That is the only judge, so it does not need to know if a kilo is worth more than a millimetre. The units do not matter.

**With few calls** there are surfaces for all the costs. Each call chooses an empty place of the front between two points $a$ and $b$ (with $k$ costs, between $k$), and takes the lowest value of each cost in them, $`z_j = \min(a_j, b_j)`$. No design is so good in everything. The call goes to the design with the smallest

```math
\max_j \frac{s_j(x) - z_j}{|a_j - b_j|},
```

that is in the middle of the empty place and in front of the line between $a$ and $b$. One of each four calls looks for the lowest value of only one cost, to make the front longer. Here each point has its own window.

**With many calls** the points of the front have children, more often where the front is empty. With three costs or more that is not enough, because almost no point beats another one and everything looks good. Then, three of each four times, the program gives an importance by chance to each cost, and the child is for the best point with it. There are three ways of making children:

- **A normal step**, where each point learns the size and the shape of its own steps, as in the method of Igel, Hansen and Roth [31]. If the child is good, the step grows, and its direction is more probable for the next time. If not, it gets smaller.
- **The difference of two other points** of the front. If the front is a line in the space of the variables, these steps go along it.
- **To take some variables of another point**, or to change only one. With pieces of a catalogue this is the best one.

At the beginning nobody knows which way is better, so it counts how much each one moves the front, and gives more calls to the good ones. No way has less than a tenth.

**The ends.** The front cannot say if there is another valley far away with something better. So three of each ten calls are for clouds, the ones of [above](#numbers-options-and-limits), that look for the lowest value of one cost, or of a sum of all of them with weights by chance. The good points that they find go to the front.

A front has no single number that says how good it is. The usual one is the *hypervolume*: the part of the space of the costs that the front beats, up to a corner that is worse than everything. [`benchmarks/fronts.py`](../benchmarks/fronts.py) uses it.

## The errors

The states of a walk are similar to the ones before, so the error is not the deviation divided by $\sqrt{n}$. `equilibrium` divides the walk in 30 parts and compares their means. The error of the heat comes from leaving out one part each time. In 60 repeated measures of a small tour, the difference with the exact value is one error, as it should be.

If the state needs more than one part to change, these errors are too small. It happens at low temperatures. Then do more steps, or see if the result changes with another seed.

## The theory

What is the mean length at a temperature $T$, without a simulation?

**The simple theory.** If each road is independent, a road of length $d$ has a weight $e^{-d/T}$, and

```math
\langle C \rangle = N \, \frac{\sum d\, e^{-d/T}}{\sum e^{-d/T}}.
```

This is the *annealed* mean [8]. It is good at high temperatures. But a place in the middle has more near places than a place in a corner, and each place uses only two roads. When it is cold the theory is wrong: the length goes to zero.

**The cavity method.** Each place $i$ has to use exactly two roads. Let us see if the road between $i$ and $j$ is used. Imagine that the place $i$ does not know anything about $j$, only about its other neighbours $k$, and call $w_k$ the weight of using the road to each one of them. If the road to $j$ is used, $i$ needs one more. If not, it needs two. The ratio is

```math
m_{i \to j} = \frac{\sum_{k} w_k}{\sum_{k \lt l} w_k w_l}, \qquad w_k = e^{-d_{ik}/T}\, m_{k \to i}, \qquad k, l \neq j.
```

Each place says $m$ to each other one, and hears what they say, until nothing changes. Then the probability of using a road is

```math
p_{ij} = \frac{y}{1 + y}, \qquad y = e^{-d_{ij}/T}\, m_{i \to j}\, m_{j \to i}, \qquad \langle C \rangle = \sum_{i \lt j} p_{ij}\, d_{ij}.
```

Krauth and Mézard [9] solved a tour with random distances in this way, and here the same equations are used for one real map. At a high temperature all the roads have a small probability, and the equations become $s_i = \sum_j e^{-d_{ij}/T} / s_j$, that is the exact theory of Dean, Lancaster and Majumdar [10] for many places. The tests compare both.

It does not know that the two roads of each place must make only one tour. Two or more small tours are also good for it. So when it is cold it is about 5 % too short.

The numbers $m$ are very large or very small, so the program uses their logarithms, and the sums without one of the places come from the sums before it and after it. In this way there are no subtractions.

## The shortest tour of many places

Beardwood, Halton and Hammersley [11] proved that the shortest tour of $N$ random places in an area $A$ is

```math
C^* \to \beta \sqrt{N A}.
```

They did not find $\beta$, but they estimated 0.749. Percus and Martin [12] found $0.7120 \pm 0.0002$, and Johnson, McGeoch and Rothberg [7] 0.7124.

[`benchmarks/limit.py`](../benchmarks/limit.py) does it in this way:

- **Without borders.** The places that are near a border have fewer neighbours, and the tour is longer. This adds a term $1/\sqrt{N}$, that is still 5 % with 400 places. If what goes out on one side comes in on the other one, the term disappears.
- **Small maps.** With 50 places or fewer it finds the shortest tour, so there is no error of the search. The correction is known [12]: $`C^*/\sqrt{N} = \beta\,(1 + \frac{1}{8N})(1 - \frac{0.0171}{N} - \frac{1.048}{N^2})`$.
- **Without the luck of the map.** If the places of a map are by chance far from each other, the tour is longer. The mean distance $D$ to the two nearest places says how much, and its real mean is known: $`\frac{5}{8}\,\Gamma(N) / \Gamma(N + \frac{1}{2})`$. So subtract the part of the length that follows $D$. The error is two or three times smaller, that is the same as five times more maps.

The result is $\beta = 0.7127 \pm 0.0005$.

## References

1. N. Metropolis, A. W. Rosenbluth, M. N. Rosenbluth, A. H. Teller and E. Teller, *Equation of state calculations by fast computing machines*, The Journal of Chemical Physics 21, 1087 (1953). [doi:10.1063/1.1699114](https://doi.org/10.1063/1.1699114)
2. W. K. Hastings, *Monte Carlo sampling methods using Markov chains and their applications*, Biometrika 57, 97 (1970). [doi:10.1093/biomet/57.1.97](https://doi.org/10.1093/biomet/57.1.97)
3. S. Kirkpatrick, C. D. Gelatt and M. P. Vecchi, *Optimization by simulated annealing*, Science 220, 671 (1983). [doi:10.1126/science.220.4598.671](https://doi.org/10.1126/science.220.4598.671)
4. B. Hajek, *Cooling schedules for optimal annealing*, Mathematics of Operations Research 13, 311 (1988). [doi:10.1287/moor.13.2.311](https://doi.org/10.1287/moor.13.2.311)
5. S. Lin and B. W. Kernighan, *An effective heuristic algorithm for the traveling-salesman problem*, Operations Research 21, 498 (1973). [doi:10.1287/opre.21.2.498](https://doi.org/10.1287/opre.21.2.498)
6. E. Bonomi and J.-L. Lutton, *The N-city travelling salesman problem: statistical mechanics and the Metropolis algorithm*, SIAM Review 26, 551 (1984). [doi:10.1137/1026105](https://doi.org/10.1137/1026105)
7. D. S. Johnson and L. A. McGeoch, *The traveling salesman problem: a case study in local optimization*, in *Local Search in Combinatorial Optimization*, edited by E. H. L. Aarts and J. K. Lenstra, Wiley, 215 (1997).
8. J. Vannimenus and M. Mézard, *On the statistical mechanics of optimization problems of the travelling salesman type*, Journal de Physique Lettres 45, 1145 (1984). [doi:10.1051/jphyslet:0198400450240114500](https://doi.org/10.1051/jphyslet:0198400450240114500)
9. W. Krauth and M. Mézard, *The cavity method and the travelling-salesman problem*, Europhysics Letters 8, 213 (1989). [doi:10.1209/0295-5075/8/3/002](https://doi.org/10.1209/0295-5075/8/3/002)
10. D. S. Dean, D. Lancaster and S. N. Majumdar, *Statistical mechanics of combinatorial optimization problems with site disorder*, Physical Review E 72, 026125 (2005). [doi:10.1103/PhysRevE.72.026125](https://doi.org/10.1103/PhysRevE.72.026125)
11. J. Beardwood, J. H. Halton and J. M. Hammersley, *The shortest path through many points*, Mathematical Proceedings of the Cambridge Philosophical Society 55, 299 (1959). [doi:10.1017/S0305004100034095](https://doi.org/10.1017/S0305004100034095)
12. A. G. Percus and O. C. Martin, *Finite size and dimensional dependence in the Euclidean traveling salesman problem*, Physical Review Letters 76, 1188 (1996). [doi:10.1103/PhysRevLett.76.1188](https://doi.org/10.1103/PhysRevLett.76.1188)
13. K. Hukushima and Y. Iba, *Population annealing and its application to a spin glass*, AIP Conference Proceedings 690, 200 (2003). [doi:10.1063/1.1632130](https://doi.org/10.1063/1.1632130)
14. W. Wang, J. Machta and H. G. Katzgraber, *Comparing Monte Carlo methods for finding ground states of Ising spin glasses: population annealing, simulated annealing, and parallel tempering*, Physical Review E 92, 013303 (2015). [doi:10.1103/PhysRevE.92.013303](https://doi.org/10.1103/PhysRevE.92.013303)
15. P. J. M. van Laarhoven, E. H. L. Aarts and J. K. Lenstra, *Job shop scheduling by simulated annealing*, Operations Research 40, 113 (1992). [doi:10.1287/opre.40.1.113](https://doi.org/10.1287/opre.40.1.113)
16. E. Nowicki and C. Smutnicki, *A fast taboo search algorithm for the job shop problem*, Management Science 42, 797 (1996). [doi:10.1287/mnsc.42.6.797](https://doi.org/10.1287/mnsc.42.6.797)
17. M. D. McKay, R. J. Beckman and W. J. Conover, *A comparison of three methods for selecting values of input variables in the analysis of output from a computer code*, Technometrics 21, 239 (1979). [doi:10.2307/1268522](https://doi.org/10.2307/1268522)
18. M. D. Morris and T. J. Mitchell, *Exploratory designs for computational experiments*, Journal of Statistical Planning and Inference 43, 381 (1995). [doi:10.1016/0378-3758(94)00035-T](https://doi.org/10.1016/0378-3758(94)00035-T)
19. E. K. Burke, G. Kendall and G. Whitwell, *A new placement heuristic for the orthogonal stock-cutting problem*, Operations Research 52, 655 (2004). [doi:10.1287/opre.1040.0109](https://doi.org/10.1287/opre.1040.0109)
20. B. Bošković, F. Brglez and J. Brest, *Low-autocorrelation binary sequences: on improved merit factors and runtime predictions to achieve them*, Applied Soft Computing 56, 262 (2017). [doi:10.1016/j.asoc.2017.02.024](https://doi.org/10.1016/j.asoc.2017.02.024)
21. T. Packebusch and S. Mertens, *Low autocorrelation binary sequences*, Journal of Physics A 49, 165001 (2016). [doi:10.1088/1751-8113/49/16/165001](https://doi.org/10.1088/1751-8113/49/16/165001)
22. N. Hansen, *The CMA evolution strategy: a tutorial* (2016). [arXiv:1604.00772](https://arxiv.org/abs/1604.00772)
23. N. Hansen, *Benchmarking a BI-population CMA-ES on the BBOB-2009 function testbed*, Genetic and Evolutionary Computation Conference, 2389 (2009). [doi:10.1145/1570256.1570333](https://doi.org/10.1145/1570256.1570333)
24. R. Tanabe and A. S. Fukunaga, *Improving the search performance of SHADE using linear population size reduction*, IEEE Congress on Evolutionary Computation, 1658 (2014). [doi:10.1109/CEC.2014.6900380](https://doi.org/10.1109/CEC.2014.6900380)
25. D. Kraft, *Algorithm 733: TOMP–Fortran modules for optimal control calculations*, ACM Transactions on Mathematical Software 20, 262 (1994). [doi:10.1145/192115.192124](https://doi.org/10.1145/192115.192124)
26. R. Hamano, S. Saito, M. Nomura and S. Shirakawa, *CMA-ES with margin*, Genetic and Evolutionary Computation Conference, 639 (2022). [doi:10.1145/3512290.3528827](https://doi.org/10.1145/3512290.3528827), [arXiv:2205.13482](https://arxiv.org/abs/2205.13482)
27. A. Atamna, A. Auger and N. Hansen, *Linearly convergent evolution strategies via augmented Lagrangian constraint handling*, Foundations of Genetic Algorithms, 149 (2017). [doi:10.1145/3040718.3040732](https://doi.org/10.1145/3040718.3040732)
28. T. Takahama and S. Sakai, *Constrained optimization by the ε constrained differential evolution with an archive and gradient-based mutation*, IEEE Congress on Evolutionary Computation, 1 (2010). [doi:10.1109/CEC.2010.5586484](https://doi.org/10.1109/CEC.2010.5586484)
29. H.-M. Gutmann, *A radial basis function method for global optimization*, Journal of Global Optimization 19, 201 (2001). [doi:10.1023/A:1011255519438](https://doi.org/10.1023/A:1011255519438)
30. R. G. Regis, *Constrained optimization by radial basis function interpolation for high-dimensional expensive black-box problems with infeasible initial points*, Engineering Optimization 46, 218 (2014). [doi:10.1080/0305215X.2013.765000](https://doi.org/10.1080/0305215X.2013.765000)
31. C. Igel, N. Hansen and S. Roth, *Covariance matrix adaptation for multi-objective optimization*, Evolutionary Computation 15, 1 (2007). [doi:10.1162/evco.2007.15.1.1](https://doi.org/10.1162/evco.2007.15.1.1)
