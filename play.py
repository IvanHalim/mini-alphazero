"""Play in the local browser app or a terminal."""
import argparse
from pathlib import Path
import torch
from mini_alphazero.games import make_game
from mini_alphazero.models import load_model
from mini_alphazero.factory import make_agent
from mini_alphazero.web.server import serve


def bundled_models():
    root = Path(__file__).resolve().parent
    paths = {"tictactoe": root / "checkpoints/tictactoe.pt",
             "othello6": root / "evidence/othello6/standard/seed-7/model-012.pt"}
    return {name: path for name, path in paths.items() if path.is_file()}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cli',action='store_true',help='Use terminal instead of browser app')
    parser.add_argument('--game',choices=('tictactoe','othello6','othello8'),default='tictactoe',help='Terminal mode game')
    parser.add_argument('--agent',choices=('neural','policy','uct','minimax','random'),default='neural',help='Terminal opponent')
    parser.add_argument('--checkpoint',type=Path,help='Optional trained model; browser adds it to the available games')
    parser.add_argument('--human',type=int,choices=(1,-1),default=1,help='Terminal player: first 1 or second -1')
    parser.add_argument('--simulations',type=int,default=64)
    parser.add_argument('--port',type=int,default=8765)
    args=parser.parse_args()
    torch.set_num_threads(1)
    defaults = bundled_models()
    if not args.cli:
        paths = list(defaults.values()) + ([args.checkpoint] if args.checkpoint else [])
        serve(paths,args.port)
        return
    game=make_game(args.game)
    model=None
    if args.agent in ('neural','policy'):
        checkpoint = args.checkpoint or defaults.get(game.name)
        if checkpoint is None:
            parser.error("This game needs --checkpoint for neural play")
        loaded,model,_=load_model(checkpoint)
        if loaded.name!=game.name:parser.error('Checkpoint does not match --game')
    agent=make_agent(game,args.agent,42,args.simulations,model)
    state=game.initial_state()
    while game.terminal_value(state) is None:
        symbols={1:'X',-1:'O',0:'.'}
        print('\n'.join(' '.join(symbols[v] for v in state.board[r*game.size:(r+1)*game.size]) for r in range(game.size)))
        if state.to_play==args.human:
            legal=game.legal_actions(state)
            print('Legal zero-based actions:',legal,'(pass is N*N in Othello)')
            try:
                raw=input('Move (or q to quit): ').strip()
                if raw.lower()=='q':return
                action=int(raw)
                if action not in legal:raise ValueError()
            except EOFError:
                return
            except ValueError:
                print('Enter a listed action, or q.');continue
        else:
            action=agent.choose(state)
            print('Computer:',action)
        state=game.next_state(state,action)
    print('\n'.join(' '.join(symbols[v] for v in state.board[r*game.size:(r+1)*game.size]) for r in range(game.size)))
    winner=game.terminal_value(state)*state.to_play
    print('Draw' if not winner else 'You won' if winner==args.human else 'Computer won')


if __name__=='__main__':main()
