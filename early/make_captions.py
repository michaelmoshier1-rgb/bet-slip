"""Builds captions.json: the short, general reasons posted with each play. Mike's rule (Jan 1): never show how the model works, so no stats, ratings, line talk
or "our number". Each caption = two ideas + one or two supporting lines, all written by hand below; {a|b} picks a wording. No claims about a team's facts
(records, injuries, venue): only what we expect or what could happen. usage: python make_captions.py"""
import collections
import functools
import json
import os
import random
import re

OVER_A = """pace|We expect a {faster|quicker} pace of play in this matchup.
pace|This one {sets up|shapes up} as an up-and-down game.
pace|We see both teams looking to {push the ball|get out and run}.
pace|We expect plenty of possessions {on both ends|from start to finish} here.
pace|Neither side figures to {slow this down|milk the clock} much.
pace|The tempo {should|could} be a real factor in this one.
pace|Quick shots early in the clock {should|could} keep this moving.
trans|Transition chances {should|could} come easy in this spot.
trans|We expect {easy buckets|open looks} on the break to add up.
trans|Live-ball turnovers {could|should} turn into quick points the other way.
trans|Long rebounds {could|should} lead to run-outs and easy layups.
shoot|We like both offenses to find {clean looks|a rhythm} from outside.
shoot|We expect the three ball to {play a big part|be a factor} here.
shoot|Good spacing {should|could} open things up for shooters here.
shoot|We see enough shooting on the floor to {keep this moving|keep the scoreboard busy}.
shoot|If the outside shots {fall early|drop early}, this can get going in a hurry.
shoot|We expect {open threes|kick-out looks} to be there all game.
paint|We expect {points in the paint|finishes at the rim} to come steadily.
paint|Both sides {should|could} be able to get downhill and {finish|create}.
paint|We see the interior defense {struggling to hold up|getting tested} here.
paint|Drives to the rim {should|could} be there all game.
foul|We expect {trips to the free throw line|the whistle} to play a role.
foul|Free throws {could|should} add quiet points all game.
foul|Foul trouble {could|might} loosen up the defense on both ends.
foul|Late fouling {could|might} tack on points if this one stays close.
def|We see {defensive breakdowns|missed rotations} leading to easy scores.
def|We don't expect either defense to {get many stops in a row|string stops together}.
def|Perimeter defense {could|might} be an issue for both teams here.
def|Both offenses have the edge over the defenses {in our view|as we see it}.
def|Getting consistent stops {looks|could be} tough for both teams.
reb|Second-chance points {could|should} push this one along.
reb|We expect extra possessions off the offensive glass.
reb|Putbacks and kick-outs off misses {could|should} keep the points coming.
flow|We expect both offenses to settle in {early|quickly}.
flow|We like the ball movement to {create good shots|stay sharp} in this spot.
flow|This feels like a game where both teams {trade buckets|answer each other}.
flow|We see {a clean offensive game|good offensive flow} from both sides.
flow|Both offenses {should|could} be comfortable with how this one is played.
flow|We expect {good shot selection|strong execution} in the half court.
flow|Once one offense gets going, the other {should|will likely} have to keep up.
bench|Depth {could|should} keep fresh legs and scoring on the floor.
bench|We expect {scoring off the bench|a lift from the second units} on both sides.
late|Tired legs on defense {could|might} open things up after halftime.
late|The second half {could|should} open up in a big way.
late|We expect the scoring to {pick up|build} as this one goes on.
match|The matchups {favor|lean toward} the offenses in this one.
match|We like the guards to {get where they want|control things} on both ends.
match|Mismatches {should|could} be there for both teams to attack.
match|The style of both teams {points to|sets up for} a higher-scoring game.
match|We expect both coaches to {let their offenses play|lean on their offense}."""
OVER_B = """pace|More possessions means more chances to score.
pace|A few quick stretches can change the whole total.
pace|Give us tempo and we like our chances.
pace|The more this opens up, the better for us.
pace|We want to see {more trips up and down|more shots go up}.
trans|Easy points in transition would go a long way.
trans|Fast-break points {could|should} be the difference.
shoot|A couple of hot stretches from deep would {help a lot|go a long way}.
shoot|It only takes one {shooter|team} getting hot.
shoot|Open shots {should|tend to} fall sooner or later.
shoot|We'll trust the shooters here.
paint|Easy looks inside {should|could} keep the scoring steady.
paint|Points at the rim add up fast.
foul|Free throws late {could|might} help too.
foul|A few extra trips to the line won't hurt either.
foul|The stripe {could|might} be our friend in the final minutes.
def|Stops {could|should} be hard to come by.
def|We don't see the defenses taking over this game.
def|Breakdowns on defense {could|should} do the rest.
reb|Extra chances off the glass are a bonus.
reb|Second looks {could|should} keep possessions alive.
flow|We like the points here.
flow|We see {both teams|each side} doing their part.
flow|This has the {look|feel} of a fun one to watch.
flow|Both teams {should|could} get into the flow early.
flow|We're backing the offenses in this one.
flow|We expect {a steady stream of points|scoring in bunches}.
flow|We'd rather be on the side of the points here.
bench|Fresh legs off the bench only help.
late|The final ten minutes {could|should} get interesting.
late|We like where this one is headed after the break.
late|Even a slow start {shouldn't|wouldn't} scare us off.
late|We expect it to {loosen up|open up} late.
match|The matchup {suits|works for} the over.
match|We like how these two styles fit together.
match|Styles make games, and we like this one for points.
match|That's {a recipe|a good setup} for a lot of scoring.
match|We think the offenses win out.
flow|We're happy to root for buckets.
flow|Over looks like the right side to us."""
UNDER_A = """pace|We expect a {slower|more deliberate} pace of play in this matchup.
pace|This one {sets up|shapes up} as a half-court game.
pace|We see both teams {using the clock|taking their time} on offense.
pace|We expect {long possessions|fewer trips up and down} here.
pace|Neither side figures to {rush things|push the ball} much.
pace|The tempo {should|could} be on the slow side in this one.
pace|We see this turning into a {grind|possession-by-possession game}.
trans|We don't expect many easy points in transition.
trans|Both teams {should|could} get back and take away the break.
trans|Without run-outs, {buckets|points} will have to be earned.
shoot|Shooting droughts {could|might} play a big part in this one.
shoot|We see a few {cold stretches|scoreless stretches} from outside here.
shoot|We expect {contested jumpers|tough looks} to be the story.
shoot|The outside shots {may not|might not} come easy for either side.
shoot|We could see both teams {settling for|living on} tough shots.
shoot|If the threes don't fall, points {could|will} be hard to find.
paint|We expect the paint to be {packed|crowded}.
paint|Finishing at the rim {could|should} be a challenge for both teams.
paint|Rim protection {could|should} make layups hard to come by.
paint|We see both defenses {walling off the lane|taking away drives}.
foul|We don't expect this one to turn into a free throw contest.
foul|If the officials let them play, points {could|should} stay down.
foul|Missed free throws {could|might} help keep the score down.
foul|We see a {physical game|physical style} without many bailout whistles.
def|We expect the defenses to {set the tone|lead the way}.
def|We like both teams to {string stops together|get key stops}.
def|Ball pressure {could|should} throw both offenses off.
def|We see {active hands|tight coverage} making life hard on the guards.
def|Both defenses have the edge over the offenses {in our view|as we see it}.
def|We expect {good rotations|solid help defense} to take away clean looks.
reb|One-and-done possessions {could|should} be common here.
reb|We expect both teams to {finish possessions on the glass|limit second chances}.
reb|Clean defensive rebounding {should|could} keep extra points off the board.
flow|We expect both offenses to {take a while to get going|start slowly}.
flow|This feels like a game where every {bucket|point} is a battle.
flow|We see {choppy stretches|stop-and-start play} on offense.
flow|Turnovers {could|might} kill a lot of possessions here.
flow|We don't see either offense finding an easy rhythm.
flow|Empty trips {could|should} add up for both teams.
flow|We expect {forced shots late in the clock|a lot of late-clock shots}.
bench|We don't expect much scoring from the second units.
bench|Short scoring depth {could|might} show up when the starters sit.
late|We expect things to {tighten up|slow down} late.
late|Tired legs {could|might} show up on the jump shots after halftime.
late|A close game late {could|should} mean long, careful possessions.
match|The matchups {favor|lean toward} the defenses in this one.
match|The style of both teams {points to|sets up for} a lower-scoring game.
match|We expect both coaches to {lean on their defense|play it safe}.
match|We see each defense taking away what the other side {likes to do|wants to do}.
match|Neither offense gets an easy matchup here {in our view|as we see it}."""
UNDER_B = """pace|Fewer possessions means fewer chances to score.
pace|A slow start would put this right where we want it.
pace|The slower this goes, the better for us.
pace|We want to see {fewer shots go up|plenty of clock used}.
pace|Every long possession helps.
trans|Take away the easy ones and the points dry up.
trans|We don't see many freebies here.
shoot|One long drought {could|might} be all it takes.
shoot|A cold stretch or two would go a long way.
shoot|We're not counting on many {open looks|clean looks}.
shoot|Misses {could|should} pile up.
paint|Nothing {should|will} come easy inside.
paint|Tough finishes {could|should} be the theme.
foul|A quiet whistle would help.
foul|We like our chances if the clock keeps running.
def|We trust the defenses here.
def|We expect stops when they matter.
def|Good defense {can|could} carry this one.
def|We see the defenses winning more possessions than they lose.
reb|One shot and out is what we want to see.
reb|No second chances keeps this under control.
flow|We like this one to stay low.
flow|We don't see {either team|either side} getting hot for long.
flow|This has the {look|feel} of a grinder.
flow|It may not be pretty, and that's fine with us.
flow|We expect points to be at a premium.
flow|We'd rather be on the side of the stops here.
flow|Ugly basketball works for us here.
flow|Under looks like the right side to us.
bench|We don't see the benches changing that.
late|The final ten minutes {could|should} get tight.
late|Even a fast start {shouldn't|wouldn't} scare us off.
late|We expect it to settle down after the break.
late|A tense finish {could|should} slow things down even more.
match|The matchup {suits|works for} the under.
match|Styles make games, and we like this one to stay low.
match|We like how these two styles cancel out.
match|That's {a recipe|a good setup} for a low score.
match|We think the defenses win out.
match|We see this being decided on the defensive end."""
FAV_A = """ctrl|We expect this side to {control the game|dictate the terms} for most of the game.
ctrl|We like this team to {set the tone|take charge} early.
ctrl|We see this side playing the game at {its own pace|the speed it wants}.
ctrl|We expect this team to {look like the better side|be the steadier side} for forty minutes.
off|We like this offense to find {good looks|answers} all game.
off|We expect this side to get the {better shots|cleaner looks}.
off|We see this offense {creating problems|causing trouble} in the half court.
off|Ball movement {should|could} lead to easy ones for this side.
off|We like this team's {scoring balance|scoring options} in this spot.
def|We expect this defense to {make things tough|create problems} from the start.
def|We like this side to {get stops in bunches|string stops together}.
def|We see this defense forcing {tough shots|bad decisions}.
def|Ball pressure {could|should} lead to easy points for this side.
def|Shooting droughts {could|might} hurt the other side here.
reb|We expect this team to {win the battle on the glass|own the boards}.
reb|Second chances {could|should} tilt this one toward our side.
reb|Size and effort on the glass {could|should} be the difference.
depth|We like this side's depth to {wear the other team down|show over forty minutes}.
depth|We expect the bench to {extend leads|keep the pressure on}.
depth|Fresh legs {could|should} help this team pull away.
tempo|The pace of this game {should|could} suit this side.
tempo|We see this team {speeding things up|controlling the tempo} when it wants to.
tempo|Transition chances {could|should} help this side build a cushion.
guard|We like the guard play to {be the difference|lead the way} here.
guard|We expect better decisions with the ball from this side.
guard|Taking care of the ball {should|could} separate this team.
guard|Turnovers {could|might} swing this one our way.
paint|We expect this side to {win the paint|get what it wants inside}.
paint|We see an edge near the rim for this team.
paint|Getting to the free throw line {could|should} help this side pull away.
shoot|We like the outside shooting to {open things up|stretch this lead}.
shoot|A hot stretch from three {could|might} blow this one open.
shoot|We see the better shooters on this side.
match|The matchups {favor|lean toward} this side in our view.
match|We like how this team {matches up|lines up} here.
match|We see this being a {tough spot|tough matchup} for the other side.
match|The style of this game {should|could} play into this team's hands.
match|We expect this side to attack the weak spots {early and often|all game}.
run|We expect one big run to {decide this|create separation}.
run|We see this team {pulling away|creating distance} after halftime.
run|A strong second half {could|should} put this one away.
run|We like this side to answer every push.
focus|We expect a {focused|sharp} effort from this team.
focus|We like this team to {execute|stay disciplined} in this spot.
focus|We see this side {finishing possessions|doing the little things} better.
focus|We expect this team to close strong."""
FAV_B = """ctrl|We're fine laying it here.
ctrl|We like them to win and cover.
ctrl|We trust the better side.
ctrl|We see this getting away from the other team.
ctrl|We expect them to lead most of the way.
off|The scoring {should|could} come in bunches.
off|They have enough ways to score to build a lead.
off|Good offense {should|could} travel through all forty minutes.
def|Stops {should|could} turn into separation.
def|We like the defense to seal it.
def|A few empty trips from the other side {could|should} be all it takes.
reb|Extra possessions {should|could} do the rest.
reb|Winning the glass usually wins the game.
depth|Depth {should|could} show late.
depth|We like the second unit to hold the lead.
tempo|We like them even more if the pace picks up.
tempo|They can win this one fast or slow.
guard|Clean ball handling protects a lead.
guard|We trust these guards late.
paint|Easy points inside keep a lead growing.
paint|Free throws late {could|should} help the cover.
shoot|A few early threes would settle this down.
shoot|We like their shooters to make it count.
match|The matchup works for us.
match|We think this is the right side.
match|We see more edges on this side than the other.
match|We don't see a good answer from the other bench.
run|One good run {could|should} be enough.
run|We like how this one finishes.
run|Look for some separation in the second half.
run|The gap {should|could} grow as the game goes on.
focus|We expect them to take care of business.
focus|We like the steadier team here.
focus|We trust them to close it out.
focus|No need to overthink this one.
focus|We're backing the team we trust more.
focus|Solid from start to finish is what we expect.
focus|We like this side here."""
DOG_A = """hang|We expect this side to {hang around|stay in this} all game.
hang|We see this one being {closer than people think|tighter than expected}.
hang|We like this team to keep it {within reach|competitive} from start to finish.
hang|We expect this to come down to the {final few possessions|final minutes}.
def|We like this defense to {keep them in it|make it a fight}.
def|We expect this side to get {enough stops|key stops} to stay close.
def|We see this defense {taking away easy looks|making every shot tough}.
def|Shooting droughts {could|might} keep the other side from pulling away.
off|We like this offense to {find its spots|do enough} here.
off|We expect this side to get {better looks than most expect|plenty of good shots}.
off|We see enough scoring on this side to {trade punches|keep up}.
off|This offense {could|should} give the other side real problems.
pace|A slower pace {could|should} help this side stay close.
pace|Fewer possessions {could|should} make it hard for anyone to run away with this.
pace|We expect this team to {play at its own speed|control the clock}.
pace|We see this side {shortening the game|keeping this in the half court}.
reb|We like this side to {compete on the glass|hold its own on the boards}.
reb|Extra possessions off the glass {could|might} keep this close.
reb|We expect this team to {win its share of loose balls|battle for every rebound}.
guard|We like this side's guards to {keep things calm|handle the pressure}.
guard|Taking care of the ball {should|could} keep this one tight.
guard|We expect steady guard play to {keep this side in it|settle things down}.
guard|Turnovers by the other side {could|might} swing this.
shoot|The three ball {could|might} keep this side right there.
shoot|A hot stretch from outside {could|might} flip this one.
shoot|We like the shooting to {travel|show up} here.
paint|We expect this side to hold up {inside|near the rim}.
paint|Getting to the free throw line {could|might} keep this close.
paint|We see this team {scoring enough inside|finishing well enough} to stay in it.
match|The matchup is {better for this side than it looks|friendlier than it looks}.
match|We like how this team {matches up|lines up} here.
match|The style of this game {should|could} suit this side.
match|We see {a few edges|a couple of mismatches} this team can use.
match|This side {could|should} make the other team uncomfortable.
depth|We expect {enough help off the bench|solid minutes off the bench} to stay in this.
depth|We like the depth on this side to {hold up|keep them fresh}.
run|We like this team to {answer runs|respond} when it gets pushed.
run|We don't see the other side {pulling away|building a big lead}.
run|We expect plenty of {lead changes|back and forth} here.
run|This team {should|could} have an answer for every run.
value|We like getting points with {this team|this side} here.
value|We think this side is being {overlooked|undervalued}.
value|We see {an upset chance|a live underdog} here.
value|We wouldn't be surprised if this side {won it outright|stole this one}.
focus|We expect a {full effort|strong effort} from this team.
focus|We like the {toughness|fight} on this side."""
DOG_B = """hang|We'll take the points.
hang|Every point {could|might} matter here.
hang|We like them to stay inside the number.
hang|A close finish works just fine for us.
hang|They don't have to win it for us to get paid.
def|Stops keep you in any game.
def|We trust the defense to travel.
def|A cold stretch from the other side would help.
off|They can score enough to hang in there.
off|A few timely buckets {should|could} do it.
pace|The slower it goes, the more these points are worth.
pace|A short game helps the underdog.
reb|Effort on the glass {should|could} go a long way.
reb|Second chances {could|might} be the difference.
guard|We like the ball in their hands late.
guard|Clean possessions {should|could} keep them close.
shoot|A few made threes change everything.
shoot|It only takes one good shooting stretch.
paint|Free throws late {could|might} help the cover.
paint|We see them holding their own inside.
match|We think this is the right side.
match|We like the matchup more than most will.
match|This is a good spot for the underdog.
match|We see more here than the spread suggests.
depth|We like their legs late.
depth|Fresh bodies {could|should} keep them in it.
run|We don't see this turning into a blowout.
run|We like them to hang tough in the second half.
run|They {should|could} be right there at the end.
value|Plenty of value on this side in our view.
value|The points are a nice cushion.
value|We'd rather have the points than lay them.
value|We're happy to be on the underdog here.
value|Give us the points in this spot.
focus|We expect them to compete for forty minutes.
focus|We like teams that don't go away.
focus|We trust this group to battle.
focus|Nothing comes easy against a team that fights."""
PK_A = """ctrl|We expect this side to {control the game|set the tone} in a coin-flip spot.
ctrl|We like this team to {take charge|look like the steadier side} early.
off|We see the {better matchups|better looks} going this side's way.
off|We like this offense to {find good looks|stay in rhythm} all game.
def|We like this defense to {get the big stops|make things tough} late.
def|Shooting droughts {could|might} hurt the other side in this one.
reb|We like this team to {win the glass|finish possessions} here.
reb|Second chances {could|should} tilt a close game our way.
guard|We expect steady guard play to {be the difference|decide this}.
guard|Taking care of the ball {should|could} separate these two.
tempo|The pace {should|could} suit this side.
tempo|We see this team playing at {its own speed|the pace it wants}.
paint|We expect this side to {win the paint|get what it wants inside}.
paint|Trips to the free throw line {could|might} swing this one.
run|We see this team {answering every push|closing strong}.
run|One good stretch after halftime {could|should} decide it."""
PK_B = """ctrl|We just need them to win.
ctrl|We trust them in a close one.
off|They have enough ways to score.
def|A few key stops {should|could} do it.
reb|Winning the boards goes a long way.
guard|We like the ball in their hands late.
tempo|They can win this fast or slow.
paint|Easy points inside would settle this down.
run|We like how this one finishes.
focus|We think this is the right side.
focus|No points needed here.
focus|We're backing the team we trust more.
match|We like the matchup.
match|We see more edges on this side than the other."""
# getting 10 points or more: nothing about winning it outright or a game that's close at the end
LONG = lambda s: "\n".join(x for x in s.strip().split("\n") if not re.search("upset|outright|final|closer than|lead changes|right there|ball in their hands|one good shooting|flip this|better for this side|real problems|Every point|swing this|close finish", x))
SIZES = dict(over=(OVER_A, OVER_B, 1500), under=(UNDER_A, UNDER_B, 1300), favorite=(FAV_A, FAV_B, 1100), underdog=(DOG_A, DOG_B, 650), longshot=(LONG(DOG_A), LONG(DOG_B), 450), pick=(PK_A, PK_B, 40))


def parse(s):
    return [tuple(x.split("|", 1)) for x in s.strip().split("\n")]


def spin(s, r):
    return re.sub(r"\{([^{}]*)\}", lambda m: r.choice(m.group(1).split("|")), s)


SKIP = {"this", "that", "them", "they", "like", "should", "could", "might", "side", "team", "expect", "here", "with", "both", "will", "want", "would", "from", "teams", "game"}
LINKS = ["Also, ", "Plus, ", "On top of that, ", "And ", "", "", ""]
ROOM = (176, 192)                 # the longest play line leaves about this much of the 280 characters; tails fill the rest on shorter ones


@functools.lru_cache(None)
def words(t):
    return {w.rstrip("s") for w in re.findall(r"[a-z]{4,}", re.sub(r"[{}|]", " ", t.lower()))} - SKIP


def start(t):
    return " ".join(t.split()[:2])


def build(A, B, n, seed):
    """n captions, no two alike: an idea, a second idea, then one or two supporting lines, all on different themes. Main ideas go round in full before any
    comes back, and the rest are always the least recently used that fit. Each keeps a few spare closing lines (tails) for posts with room left."""
    r, A, B, out, seen = random.Random(seed), parse(A), parse(B), [], set()
    uA, uB, order = collections.Counter(), collections.Counter(), []
    while len(out) < n:
        if not order:
            order = r.sample(range(len(A)), len(A))
            if out and order[0] == out[-1][0]:
                order.reverse()
        i = order.pop(0)
        for _ in range(400):
            used, W, parts = {A[i][0]}, set(words(A[i][1])), [spin(A[i][1], r)]

            def add(L, count, skip=()):
                c = [j for j in range(len(L)) if j not in skip and L[j][0] not in used and not words(L[j][1]) & W]
                c = sorted(c, key=lambda j: count[j] + 2.5 * r.random())
                for j in c:
                    t = spin(L[j][1], r)
                    if start(t) != start(parts[-1]) and sum(start(x) == start(t) for x in parts) < 2:
                        used.add(L[j][0]), W.update(words(L[j][1]))
                        return j, t
                return None
            a = add(A, uA, (i,))
            if not a:
                continue
            k = r.choice(LINKS)
            parts.append(k + (a[1][0].lower() + a[1][1:] if k else a[1]))
            js = []
            while len(" ".join(parts)) < ROOM[0]:
                b = add(B, uB)
                if not b:
                    break
                js.append(b[0]), parts.append(b[1])
            t = " ".join(parts)
            if not js or len(js) > 2 or not ROOM[0] <= len(t) <= ROOM[1] or t in seen:
                continue
            tails = [j for j in range(len(B)) if j not in js and not words(B[j][1]) & W and start(B[j][1]) != start(parts[-1]) and sum(start(x) == start(B[j][1]) for x in parts) < 2 and "{" not in B[j][1]]
            r.shuffle(tails)
            pick = {}
            for j in tails:
                pick.setdefault(len(B[j][1]) // 4, j)          # one of each length
            uA[a[0]] += 1
            uB.update(js)
            seen.add(t)
            out.append((i, t, sorted(pick.values(), key=lambda j: -len(B[j][1]))))
            break
    return dict(tails=[b[1] for b in B], list=[[t, x] for _, t, x in out])


if __name__ == "__main__":
    X = {k: build(a, b, n, k) for k, (a, b, n) in SIZES.items()}
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "captions.json"), "w") as f:
        json.dump(X, f, separators=(",", ":"), ensure_ascii=False)
    print({k: (len(v["list"]), len({x[0] for x in v["list"]}), min(len(x[0]) for x in v["list"]), max(len(x[0]) for x in v["list"])) for k, v in X.items()})
