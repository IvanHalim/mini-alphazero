from dataclasses import dataclass, field
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import urlparse
import json
import secrets
import numpy as np
from ..games import make_game
from ..factory import make_agent
from ..models import load_model


@dataclass
class GameSession:
    game: object
    agent: object
    kind: str
    human: int
    state: object
    simulations: int
    version: int = 0
    moves: list = field(default_factory=list)
    undo_stack: list = field(default_factory=list)
    analysis: dict | None = None

    def analyze(self, state, agent=None):
        searcher = agent or self.agent
        if not hasattr(searcher,"search"):
            return None
        result = searcher.search(state)
        return {"board": list(state.board), "to_play": state.to_play,
                "visits": result.visits.tolist(), "priors": result.priors.tolist(),
                "q_values": result.q_values.tolist(), "root_value": result.root_value,
                "leaf_value": result.leaf_value, "action": int(np.argmax(result.policy)),
                "mode": searcher.mode}

    def computer_turn(self):
        if self.game.terminal_value(self.state) is None and self.state.to_play != self.human:
            self.analysis = self.analyze(self.state)
            action = self.analysis['action'] if self.analysis else self.agent.choose(self.state)
            self.moves.append({"player": self.state.to_play, "action": action})
            self.state = self.game.next_state(self.state,action)

    def move(self, action, version):
        if version != self.version:
            raise ValueError("This move is stale. Start a new game or refresh the position.")
        if self.state.to_play != self.human or self.game.terminal_value(self.state) is not None:
            raise ValueError("It is not your turn")
        new_state = self.game.next_state(self.state,action)
        self.undo_stack.append((self.state,list(self.moves),self.analysis))
        self.moves.append({"player": self.state.to_play,"action": action})
        self.state = new_state
        self.computer_turn()
        self.version += 1

    def undo(self):
        if self.undo_stack:
            self.state,self.moves,self.analysis = self.undo_stack.pop()
            self.version += 1

    def payload(self):
        value=self.game.terminal_value(self.state)
        return {"game": self.game.name,"size": self.game.size,"board": list(self.state.board),
                "to_play": self.state.to_play,"human": self.human,"agent": self.kind,
                "legal": list(self.game.legal_actions(self.state)),"finished": value is not None,
                "winner": int(value*self.state.to_play) if value is not None else None,
                "version": self.version,"moves": self.moves,"analysis": self.analysis,
                "can_undo": bool(self.undo_stack),"simulations": self.simulations}


class Laboratory:
    def __init__(self, checkpoints=()):
        self.models,self.metadata,self.sessions = {},{},{}
        self.lock=Lock()
        for path in checkpoints:
            game,model,meta=load_model(path)
            self.models[game.name],self.metadata[game.name]=model,meta

    def info(self):
        return {"games": ["tictactoe","othello6","othello8"],
                "models": self.metadata,"session_limit": 32}

    def create(self, data):
        game=make_game(data.get('game','tictactoe'))
        kind=data.get('agent','neural')
        human=data.get('human',1)
        simulations=data.get('simulations',64)
        if type(human) is not int or human not in (-1,1):
            raise ValueError("Choose first or second player")
        if type(simulations) is not int or not 8<=simulations<=256:
            raise ValueError("Choose 8..256 simulations")
        seed=data.get('seed',42)
        if type(seed) is not int or not 0<=seed<2**32:
            raise ValueError("seed must be an integer from 0 to 2^32-1")
        agent=make_agent(game,kind,seed,simulations,self.models.get(game.name),depth=3)
        session=GameSession(game,agent,kind,human,game.initial_state(),simulations)
        session.computer_turn()
        if len(self.sessions)>=32:
            self.sessions.pop(next(iter(self.sessions)))
        token=secrets.token_urlsafe(24)
        self.sessions[token]=session
        return {"session": token,**session.payload()}

    def action(self, route, data):
        if route=='/api/new':
            return self.create(data)
        token=data.get('session')
        if token not in self.sessions:
            raise ValueError("Session expired. Start a new game.")
        session=self.sessions[token]
        if route=='/api/move':
            action=data.get('action')
            if type(action) is not int:
                raise ValueError("action must be an integer")
            session.move(action,data.get('version'))
        elif route=='/api/undo':
            session.undo()
        elif route=='/api/hint':
            if session.game.terminal_value(session.state) is not None:
                raise ValueError("The game is finished")
            searcher=session.agent
            if not hasattr(searcher,'search'):
                searcher=make_agent(session.game,'uct',seed=99,simulations=session.simulations)
            session.analysis=session.analyze(session.state,searcher)
        else:
            raise ValueError("Unknown operation")
        return {"session": token,**session.payload()}


class Handler(BaseHTTPRequestHandler):
    def __init__(self,*args,lab,**kwargs):
        self.lab=lab
        super().__init__(*args,**kwargs)

    def send(self,status,body,mime='application/json; charset=utf-8'):
        if not isinstance(body,bytes): body=json.dumps(body).encode()
        self.send_response(status)
        self.send_header('Content-Type',mime)
        self.send_header('Content-Length',str(len(body)))
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Content-Type-Options','nosniff')
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path=urlparse(self.path).path
        if path=='/':
            self.send(200,Path(__file__).with_name('index.html').read_bytes(),'text/html; charset=utf-8')
        elif path=='/api/info':
            self.send(200,self.lab.info())
        elif path=='/api/results':
            report=Path(__file__).resolve().parents[2]/'benchmarks/arena.json'
            self.send(200,json.loads(report.read_text()) if report.exists() else {"results":[]})
        else:
            self.send(404,{"error":"Not found"})

    def do_POST(self):
        # This is a local app. Reject cross-origin writes and arbitrary browser content types.
        origin=self.headers.get('Origin')
        host=self.headers.get('Host','')
        if origin and origin!=f'http://{host}':
            return self.send(403,{"error":"Cross-origin request rejected"})
        if self.headers.get('Content-Type','').split(';')[0]!='application/json':
            return self.send(415,{"error":"Expected application/json"})
        try:
            length=int(self.headers.get('Content-Length','0'))
            if not 0<length<=16384:
                raise ValueError("Invalid request length")
            data=json.loads(self.rfile.read(length))
            if not isinstance(data,dict): raise ValueError("Expected a JSON object")
            with self.lab.lock:
                result=self.lab.action(urlparse(self.path).path,data)
            self.send(200,result)
        except (ValueError,TypeError,KeyError) as error:
            self.send(400,{"error":str(error)})

    def log_message(self,*args):
        pass


def serve(checkpoints=(),port=8765):
    lab=Laboratory(checkpoints)
    server=ThreadingHTTPServer(('127.0.0.1',port),partial(Handler,lab=lab))
    print(f'Mini-AlphaZero: http://127.0.0.1:{server.server_port}  (Ctrl+C to stop)',flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
