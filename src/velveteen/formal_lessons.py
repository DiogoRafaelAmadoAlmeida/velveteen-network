"""Original worked examples for local study. The generated text is dedicated to CC0 1.0."""

DOMAINS = ("mathematics", "science", "programming")


def _mathematics(task, a, b):
    if task == 0:
        return f"What is {a} + {b}?\n{a+b}. Start at {a} and count forward {b} steps."
    if task == 1:
        return (f"Ana had {a+b} stamps and gave away {b}. How many remain?\n"
                f"{a} stamps. Subtract {b} from {a+b}.")
    if task == 2:
        return (f"How many tiles fill {a} rows of {b} tiles each?\n"
                f"{a*b} tiles. Multiply the number of rows by the row length.")
    if task == 3:
        return (f"Split {a*b} beads equally among {a} friends. How many does each get?\n"
                f"{b} beads. Check by multiplying {a} × {b} = {a*b}.")
    if task == 4:
        return (f"What is {a*b}/{(a+1)*b} in lowest terms?\n"
                f"{a}/{a+1}. Divide both terms by {b} to get consecutive integers.")
    if task == 5:
        return f"What is {5*a}% of {20*b}?\n{a*b}. One twentieth is {b}, and {5*a}% is {a} twentieths."
    if task == 6:
        return (f"A ribbon measures {a} m and {b} cm. How long is it in centimetres?\n"
                f"{a*100+b} cm. Each metre adds 100 cm to the extra {b} cm.")
    if task == 7:
        return (f"How many minutes are in {a} hours and {b} minutes?\n"
                f"{60*a+b} minutes. Multiply {a} by 60, then add {b}.")
    if task == 8:
        x = 2*b + 1
        return (f"If {a}x + {b} = {a*x+b}, what is x?\n"
                f"x = {x}. Subtract {b} to get {a}x = {a*x}, then divide by {a}.")
    if task == 9:
        return (f"Each step adds the same amount. What follows {a}, {a+b}, {a+2*b}?\n"
                f"{a+3*b}. The gap is {b}, so add {b} to {a+2*b}.")
    if task == 10:
        return (f"A rectangle measures {a} cm by {b} cm. What is its perimeter?\n"
                f"{2*(a+b)} cm. Two sides of each length give 2 × ({a} + {b}).")
    if task == 11:
        return (f"A triangle has base {2*a} m and height {b} m. What is its area?\n"
                f"{a*b} m². Halve the base and multiply by the perpendicular height.")
    if task == 12:
        return (f"What is the mean of {a}, {a+b} and {a+2*b}?\n"
                f"{a+b}. Divide their sum, {3*(a+b)}, by three.")
    if task == 13:
        return (f"Léo has {a} pens. Mei has {b} more than Léo. How many do they have together?\n"
                f"{2*a+b} pens. Mei has {a+b}, so add {a} and {a+b}.")
    if task == 14:
        return (f"Pick one ball uniformly from {a} red and {b} blue balls. What is the chance of red?\n"
                f"{a}/{a+b}. There are {a} red choices out of {a+b} equally likely choices.")
    boxes, left = divmod(10*a+b, b)
    noun = "box" if boxes == 1 else "boxes"
    return (f"How many boxes can you fill with {10*a+b} pears if each holds {b}?\n"
            f"{boxes} {noun}. Divide {10*a+b} by {b} to get {boxes} with remainder {left}.")


def _science(task, a, b):
    if task == 0:
        return (f"A cart travels {a*b} m in {b} s. What is its average speed?\n"
                f"{a} m/s. Divide the distance by the elapsed time.")
    if task == 1:
        return (f"A sled of mass {a} kg accelerates at {b} m/s². How large is the net force?\n"
                f"{a*b} N. Multiply mass by acceleration.")
    if task == 2:
        return (f"A lamp draws {a} W for {b} s. How much energy does it use?\n"
                f"{a*b} J. Each watt means one joule per second.")
    if task == 3:
        return (f"How much water does {a} mm of rain deposit on {b} m² of level ground?\n"
                f"{a*b} L. A layer 1 mm deep over 1 m² holds one litre.")
    if task == 4:
        return (f"A moon takes {a} days per orbit. How long do {b} orbits take?\n"
                f"{a*b} days. Multiply the orbital period by the orbit count.")
    if task == 5:
        return (f"The air warms from -{a} °C to {b} °C. How large is the rise?\n"
                f"{a+b} °C. The rise to zero is {a} degrees, then another {b} degrees.")
    if task == 6:
        return (f"The tide falls from {a+b} cm to {a} cm on a gauge. How far did it fall?\n"
                f"{b} cm. Subtract the final level from the initial level.")
    if task == 7:
        return (f"A balance reads {a} g for one rock and {b} g for another. What is their combined mass?\n"
                f"{a+b} g. Add the masses measured in grams.")
    if task == 8:
        return (f"A foam sample of mass {a*b} g occupies {b} L. What is its mean density?\n"
                f"{a} g/L. Divide mass by volume.")
    if task == 9:
        return (f"A wave has wavelength {a} cm and frequency {b} Hz. How fast do its crests travel?\n"
                f"{a*b} cm/s. Each second, a crest moves {b} wavelengths.")
    if task == 10:
        return (f"Sound travels at {330+a} m/s. An echo from a cliff returns after {2*b} s. How far is the cliff?\n"
                f"{(330+a)*b} m. Multiply the speed by the one-way time of {b} s.")
    if task == 11:
        return (f"A telescope records {a} images every minute for {b} minutes. How many images is that?\n"
                f"{a*b}. Multiply the rate by the observing time.")
    if task == 12:
        return (f"A steady current of {a} A flows for {b} s. How much charge passes?\n"
                f"{a*b} C. An ampere is one coulomb per second.")
    if task == 13:
        return (f"A planet rotates once in {a} hours. How long do {b} half turns take?\n"
                f"{30*a*b} minutes. Half of {60*a} minutes is {30*a} minutes per half turn.")
    if task == 14:
        return (f"Stars lie {a} and {a+b} light-years away. How much longer does light from the farther star take?\n"
                f"{b} years. Light crosses one light-year per year in vacuum.")
    return (f"Mud builds up at {a} mm per year for {b} years. How thick is the layer without compaction?\n"
            f"{a*b} mm. Multiply the yearly gain by the elapsed years.")


def _programming(task, a, b):
    if task == 0:
        return f"sum([{a}, {b}])", a+b, "The sum function adds all the list items"
    if task == 1:
        return f"list(range({a}, {a+3*b}, {b}))", [a, a+b, a+2*b], "The range stops before its upper bound"
    if task == 2:
        return f"[{a}, {b}, 0][1:]", [b, 0], "The slice starts at index 1, the second item"
    if task == 3:
        return f"({a}, {b}, 0)[-2]", b, "Negative indices count back from the end"
    if task == 4:
        return f"max({a}, {b})", max(a, b), "The max function returns the greatest value"
    if task == 5:
        return f"sorted([{a}, 0, {b}])", sorted([a, 0, b]), "The default numeric order runs from low to high"
    if task == 6:
        return f"divmod({10*a+b}, {b})", divmod(10*a+b, b), "The pair gives the quotient and remainder"
    if task == 7:
        return f"{a} + {b} * 2", a+2*b, "Multiplication comes before addition"
    if task == 8:
        return (f"[x + {b} for x in range({a}, {a+3})]", [a+b, a+b+1, a+b+2],
                f"The comprehension adds {b} to each of three integers")
    if task == 9:
        return f"len('é' * {a} + '星' * {b})", a+b, "Each of these symbols counts as one character"
    if task == 10:
        return f"str({a}) + str({b})", f"{a}{b}", "Adding two strings joins their text"
    if task == 11:
        return f"sum(range({a}, {a+b}))", sum(range(a, a+b)), f"The integers run from {a} through {a+b-1}"
    if task == 12:
        return f"{10*a+b} % {b}", (10*a+b) % b, "The % operator gives the remainder after division"
    if task == 13:
        return f"{{'sun': {a}, 'moon': {b}}}['moon']", b, "The key 'moon' selects its value"
    if task == 14:
        return f"{a} < {b}", a < b, "The < operator tests whether the left number is smaller"
    return f"abs({a} - {b})", abs(a-b), "Absolute value gives the distance between the numbers"


def _parameters(index):
    if 4096 <= index < 4104:
        k = index - 4096
        return 5*k % 16, 34+k, 42 + (5*k+2) % 8
    # Each task sees every ordered pair in 2..33 once per 16,384 study
    # examples. Vary both inputs on short runs, even within a single task.
    turn, task = divmod(index if index < 4096 else index - 8, 16)
    row, column = divmod(turn, 32)
    a = 2 + (column + 3*task) % 32
    b = 2 + (row + 7*column + 11*task + 3) % 32
    return task, a, b


def lesson(domain: str, index: int) -> str:
    """Return one example without a corpus or mutable state. Reserve 4096–4103 for review."""
    if domain not in DOMAINS or type(index) is not int or index < 0:
        raise ValueError("invalid lesson domain or index")
    task, a, b = _parameters(index)
    if domain == "mathematics":
        return _mathematics(task, a, b)
    if domain == "science":
        return _science(task, a, b)
    expression, output, reason = _programming(task, a, b)
    prompt = ("What does Python print?", "What output does this Python line produce?",
              "Which value does Python display?", "What appears when Python runs this?")[(a+b) % 4]
    return f"{prompt}\nprint({expression})\n{output}\n{reason}."
