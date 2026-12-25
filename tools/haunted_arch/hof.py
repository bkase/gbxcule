"""Train the overnight campaign from the four-badge visual policy."""
from __future__ import annotations

from .policy import LANDMARK, PHASE, SEEDED, EMPTY, TRAINER, Policy, Rule, train
from .terrain import cue


def upgrade(p: Policy) -> Policy:
    # Accept the R...A / R glyphs in the "make room for ..." line.
    # The teaching list does not expose its cursor. Latch a single down
    # press once the move panel has actually appeared over the prompt.
    question = [(107,150),(108,167),(109,161),(60,124)]
    p.prelude = [
        Rule([(103,145),(98,145),(100,128),(107,172),(108,174)],"advance",()),
        Rule([*question,(PHASE,21)],"advance",()),
        Rule([*question,(32,121),(SEEDED,99)],"advance",()),
        Rule([*question,(32,121)],"exit",((SEEDED,99),)),
        Rule(question,"advance",()),
    ]
    for rules in (p.rules,p.secondary,p.east):
        # The transient blank Growl counter can otherwise cause the
        # depleted Tackle cursor to bounce forever on Route 3.
        k=next(i for i,r in enumerate(rules) if r.tests[:5]==[(62,124),(72,124),(96,237),(94,127),(53,127)])
        rules.insert(k,Rule(rules[k].tests+[(EMPTY,1)],"move-1",((EMPTY,2),)))
    for rules in (p.secondary,p.east):
        rules[:0]=[Rule([(109,168),(107,150),(108,167),(110,0)],"advance",())]
    p.prelude.extend([Rule([(PHASE,17),(109,168),(107,150),(108,167),(110,0)],"advance",()),Rule([(PHASE,17),(99,145),(62,124),(72,124),(EMPTY,0)],"move-1",())])
    # A blackout may return to Vermilion with the locks still open.
    for stage in (25,26,27):
        for i in range(2507,2512):
            p.secondary.insert(-16,Rule([(PHASE,stage),*cue(i,range(90))],"exit",((PHASE,22),(LANDMARK,22))))
    k=next(i for i,r in enumerate(p.secondary) if r.tests[0]==(PHASE,23))
    p.secondary.insert(k,Rule([(PHASE,23),(LANDMARK,22),(5,124),(15,124)],"advance",((PHASE,24),)))
    from .gym import PANELS, approach, floor
    for i in range(5):
        p.experts[f"panel-{i}"]=approach(floor(True),PANELS[i],710+i,west=True)
    p.east.insert(0,Rule([(PHASE,37),(60,124),(107,147),(108,140),(109,140)],"escape",((PHASE,38),)))
    rocket(p)
    return p

from .atlas import signature, terrain
from .terrain import UP as U, DOWN as D, LEFT as L, RIGHT as R, A,B
from .policy import REPEATS
N,S=0,3
BUTTON=("wait","advance","escape","start","face-up","exit","back","face-right")
FACE={U:[(112,4)],D:[(112,0)],L:[(111,9),(112,8)],R:[(111,10)]}
MAIN=[(5,124),(15,124),(25,124),(35,124)]
DESK=(2419,3,3,U)
LEAVE=(2419,3,7,D)
CEL=(40623,41,9,U)
DIALOG=[(60,124)]
BATTLE=255

class Page:
    def __init__(self,p:Policy,key:int):
        self.p=p
        self.key=key
        self.rules=[]
        p.pages[key]=self.rules

    def rule(self,tests,button,next_key=0,*updates):
        if next_key:updates=((PHASE,next_key),*updates)
        self.rules.append(Rule(tests,BUTTON[button] if isinstance(button,int) else button,updates))

    def screen(self,i,u,v,act,button=A,next_key=0,*updates):
        pos=[(110,9),*signature(i,u,v)]
        if not hasattr(self,"markers"):self.markers=[]
        self.markers.append(pos)
        if act:
            self.rule([*pos,*FACE[act]],button,next_key,*updates)
            self.rule(pos,act)
        else:self.rule(pos,button,next_key,*updates)

    def text(self,i,next_key,btn=B):
        self.rule([*DIALOG,*cue(i,range(95,110),6)],btn,next_key)

    def heal(self,next_key):
        for i in (2438,2450,2455):
            self.text(i,next_key)
        self.rule([*DIALOG,(110,9),(112,4)],A)
        self.screen(*DESK)

    def walk(self,*goals,trails=(),blocked=(),clear=(),swim=False,unstick=True):
        terrain_rules=[r for r in self.rules if any(r.tests[:len(m)]==m for m in getattr(self,"markers",()))]
        self.rules[:]=[r for r in self.rules if r not in terrain_rules]
        self.rule(MAIN,B)
        self.rule(DIALOG,f"@{BATTLE}")
        self.rule([(110,0)],B)
        for j in (1,2,3):self.rule([(137,j)],N)
        self.rules.extend(terrain_rules)
        if unstick:
            for j in (4,7,10,13,16,17,20,21,24,25,26,30,31,32,33,36,40,41,42,48,49,52,55):
                self.rule([(REPEATS,j)],"unstick")
        name=f"trail-{self.key}"
        self.p.experts[name]=terrain(goals,trails,blocked,clear,swim)
        self.rule([],name)


def battle(p):
    q=Page(p,BATTLE)
    q.rule([(107,150),(108,167),(109,168),(110,0)],A)
    q.rule([(107,128),(108,161)],A)
    q.rule([(107,141),(108,174)],B,0,(TRAINER,1))
    q.rule([(105,133),(106,136),(TRAINER,0)],"run")
    q.rule([(105,133),(106,136)],"fight")
    moves=[(62,124),(72,124)]
    # Razor Leaf is in slot two. Switch to Cut, then Vine Whip on
    # depletion. A greyed-out move may have no digits while scrolling.
    for slot in range(4):
        at=[*moves,(95+slot,237)]
        if slot in (0,1):
            for val,idx in ((2,3),(3,2)):
                q.rule([*at,(EMPTY,val)],f"move-{idx}")
        for digit in (246,127):
            q.rule([*at,(94,127),(53,digit)],("move-3","move-0","move-3","move-2")[slot],0,(EMPTY,(2,1,2,3)[slot]))
        for val,idx in ((1,0),(2,3),(3,2)):
            q.rule([*at,(EMPTY,val)],f"move-{idx}")
        q.rule([*at,(99,145)],"move-1")
        q.rule(at,"move-0")
    q.rule([],B)


def rocket(p):
    battle(p)
    q=Page(p,38)
    q.rule([(43,80),(44,43),(112,8),(111,9),(110,9)],S,54)
    q.screen(40609,35,33,U,S,39)
    q.walk((40532,5,17,D),(40609,35,33,U))
    q=Page(p,39)
    q.rule([(110,9),(45,44),(34,44)],U,40)
    q.rule([],A)
    q=Page(p,54)
    q.rule([(1,142),(2,147),(3,141),(4,146)],B,55)
    q.rule([(110,9),(43,43),(44,43),(5,16)],L,38)
    q.rule([],A)
    q=Page(p,55)
    q.rule(MAIN,D,54)
    q.rule([],B)
    q=Page(p,40)
    q.heal(41)
    q.walk(CEL,DESK)
    # Speak to the guard, then search the poster when he moves.
    q=Page(p,41)
    q.screen(41142,10,5,L,A,42)
    q.walk(LEAVE,(40623,28,19,U),(41120,10,5,L))
    q=Page(p,42)
    q.text(41338,43)
    q.text(41342,43)
    q.screen(41329,9,5,U)
    q.walk((41329,9,5,U),clear=((41329,9,5),))
    # The lower floors have moving pads. Retain observed turning
    # directions on both sides of each one-way conveyor.
    q=Page(p,43)
    q.screen(41631,14,13,0,L)
    q.screen(41631,13,13,0,L)
    q.screen(41631,12,13,0,D)
    q.screen(41977,12,2,L)
    q.text(42112,44)
    q.walk((41365,17,4,U),(41371,23,2,D),(41381,21,8,U),(41631,19,18,U),(41967,12,2,L),
        trails=((41349,41368,U),(41371,41375,D),(41379,41415,U),(41615,41958,U)),clear=((41365,15,5),))
    q=Page(p,44)
    q.screen(42313,10,3,U)
    q.rule([(60,124),(96,180),(99,173),(109,139)],B,45)
    q.walk((42313,10,3,U))
    q=Page(p,45)
    q.screen(43036,1,2,U,A,46)
    q.walk((42313,19,10,U),(41631,25,6,D),(41381,25,19,D),(43036,1,2,U),
        trails=((42427,42484,D),(42488,42708,D)))
    for key,count in ((46,2),(51,0)):
        q=Page(p,key)
        for j in range(count):
            q.rule([(12,124),(110,0),(LANDMARK,36 if j==0 else j)],D,0,(LANDMARK,j+1))
        q.rule([(12,124),(110,0)],A,key+1)
        q.rule([],A)
    q=Page(p,47)
    q.screen(43067,25,14,0,U,48)
    q.screen(43067,24,14,0,U,48)
    q.walk((43036,2,1,U),(43067,25,14,U))
    q=Page(p,48)
    q.screen(43070,23,13,U)
    q.rule([(105,133),(106,136)],"fight",56,(TRAINER,1))
    q.walk((43070,23,13,U))
    q=Page(p,56)
    q.screen(43243,25,12,R,A,57)
    q.walk((43243,25,12,R))
    q=Page(p,57)
    q.screen(43489,24,3,R,A,49)
    q.walk((43067,25,12,U),(43474,24,3,R),trails=((43065,43240,U),(43474,43489,R)))
    q=Page(p,49)
    q.screen(43706,24,2,R)
    q.rule([(60,124),(96,180),(99,173),(109,146)],B,50)
    q.walk((43706,24,2,R))
    q=Page(p,50)
    q.screen(43841,1,2,U,A,51)
    q.walk((43706,25,15,D),(43841,1,2,U))
    q=Page(p,52)
    q.heal(53)
    q.walk((43841,2,1,U),(43995,21,2,U),(44161,16,17,D),CEL,DESK,trails=((43864,44156,U),))
    tower(p)


def tower(p):
    q=Page(p,53)
    q.screen(44566,2,5,0,R,58)
    q.walk(LEAVE,(40623,49,10,R),(44514,5,13,U),(44545,4,4,U),(44566,47,2,U))
    q=Page(p,58)
    q.heal(59)
    q.walk((44566,47,2,U),(44610,4,7,D),(44631,59,8,R),(44740,3,5,U),DESK)
    q=Page(p,59)
    q.text(46191,60)
    q.screen(46181,11,9,0,D,60)
    q.walk(LEAVE,(44740,14,5,U),(44762,18,9,R),(44780,3,9,L),(45312,18,9,R),(45601,3,9,L),(46181,11,9,L))
    q=Page(p,60)
    q.screen(44740,3,6,0,R,59)
    q.screen(46232,6,7,D,A,63)
    q.walk((46181,18,9,R),(46232,6,7,D))
    q=Page(p,63)
    q.screen(44740,3,6,0,R,59)
    q.rule([(90,128),(91,145),(92,142),(93,150),(105,133),(106,136)],"fight")
    q.screen(47851,11,3,L)
    q.screen(47942,2,1,R)
    q.text(47981,61)
    resist(q)
    q.walk((46232,9,16,D),(47851,11,3,L),(47942,2,1,R),clear=((46232,6,8),))
    q=Page(p,61)
    q.heal(62)
    q.walk((47942,2,7,D),(44740,3,5,U),DESK)
    fuchsia(p)


def fuchsia(p):
    q=Page(p,62)
    q.screen(48291,5,0,0,D,64)
    q.screen(48291,4,0,0,D,64)
    q.walk(LEAVE,(44740,9,17,D),(48344,11,15,D),(48291,5,7,D))
    q=Page(p,64)
    q.rule([(LANDMARK,23),(110,9),*signature(48344,10,61)],D,67)
    q.screen(48344,10,61,D,S,65)
    q.walk((48291,5,7,D),(48344,10,61,D))
    q=Page(p,65)
    q.rule([(12,124),(22,124),(32,124)],N,66,(LANDMARK,1))
    q.rule([(1,142),(2,147),(3,141),(4,146)],B,65,(LANDMARK,3))
    q.rule([(0,237),(91,128)],B,65,(LANDMARK,4))
    q.rule([*MAIN,(LANDMARK,3)],D,0,(LANDMARK,4))
    q.rule([*MAIN,(LANDMARK,4)],D,0,(LANDMARK,5))
    q.rule(MAIN,A)
    q.rule([(110,9)],S)
    q.rule([],B)
    q=Page(p,66)
    for j,btn in enumerate([D]*20+[U,A],1):
        q.rule([(12,124),(22,124),(LANDMARK,j)],btn,0,(LANDMARK,j+1))
    q.rule([(57,237),(58,146)],A,67)
    q.rule([],A)
    q=Page(p,67)
    q.screen(44740,3,6,0,D,62)
    resist(q)
    q.screen(52101,7,4,0,L,68)
    q.screen(52101,7,5,0,L,68)
    q.walk((48344,11,107,D),(50352,0,8,L),(51180,0,44,L),(52055,14,8,L),(52101,0,4,L),clear=((48344,10,62),),trails=((49920,50346,D),(50347,51167,L),(51170,52032,L),(52033,52095,L)))
    q=Page(p,68)
    q.heal(69)
    q.walk((52101,0,4,L),(52055,0,9,L),(52154,19,27,U),DESK)
    q=Page(p,69)
    resist(q)
    q.screen(54778,3,10,R)
    q.text(54762,70)
    q.text(54765,70)
    q.walk(LEAVE,(52154,5,27,U),(52639,3,10,R))
    q=Page(p,70)
    q.heal(71)
    q.walk((54778,4,17,D),(52154,19,27,U),DESK)
    safari(p)


def resist(q):
    q.rule([(62,124),(72,124),(53,246),(94,127)],"@255")
    for mon in ("UBAT","OLBA","OFFI","EEZI","RIME","UK  ","RBOK","KANS"):
        q.rule([(62,124),(72,124),(EMPTY,0),*((90+j,ord(ch)+63 if ch!=" " else 127) for j,ch in enumerate(mon))],"move-0")

PARK=(52154,18,3,U)
GATE=(56009,4,0,U)
EAST=(56086,29,10,R)

def ball(q,catch=0):
    menu=[(60,124),(99,241),(100,150)]
    if catch:
        q.rule([*menu,(90,128),(91,141),(92,134),(93,128)],A)
        q.text(57664,catch)
    q.rule([*menu,(107,237)],R)
    q.rule([*menu,(134,R)],D)
    q.rule(menu,A)

def entry(q):
    q.rule([(110,9),(60,124),(44,56)],A)
    q.rule([(110,9),(60,124),(44,55)],A)
    q.rule([(110,9),(60,124),(44,1)],A)

def safari(p):
    q=Page(p,71)
    entry(q)
    ball(q)
    q.screen(56695,19,6,D)
    q.rule([(60,124),(96,180),(99,173),(109,134)],B,72)
    q.walk(LEAVE,PARK,GATE,EAST,(56139,0,5,L),(56392,2,35,D),(56695,19,6,D),
        trails=((56078,56125,R),(56129,56373,L),(56375,56459,U),(56472,56685,D)))
    q=Page(p,72)
    ball(q)
    q.screen(56739,2,3,R)
    q.rule([(60,124),(109,135),(96,162),(99,164)],B,73)
    q.walk((56695,3,3,U),(56739,2,3,R))
    q=Page(p,73)
    q.screen(56695,3,5,0,R)
    q.screen(56695,4,5,0,L)
    q.screen(57047,1,3,R)
    q.rule([(60,124),(109,135),(96,162),(99,164),(15,34)],B,74)
    q.walk((56739,2,7,D),(56695,3,5,D),(56009,4,5,D),(52154,27,27,U),(57047,1,3,R))
    q=Page(p,74)
    ball(q,75)
    entry(q)
    q.screen(56139,16,24,0,L)
    q.screen(56139,15,24,0,R)
    q.walk((57047,4,7,D),PARK,GATE,EAST,(56139,16,24,L))
    q=Page(p,75)
    q.rule([],B)
