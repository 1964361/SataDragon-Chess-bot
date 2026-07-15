import berserk
import chess
import threading
import time
from grandmaster_ai import UltimateChessAI

# ==========================================
# 1. YOUR LICHESS API TOKEN
# ==========================================
LICHESS_TOKEN = "your_api"

# ==========================================
# 2. INITIALIZE THE AI
# ==========================================
print("Booting up Grandmaster Engine...")
engine = UltimateChessAI()

# Train the engine on your CSV (Uncomment and put your CSV path if needed)
try:
    engine.train_on_csv("Book 61(Sheet1).csv")
except Exception as e:
    print(f"Running without CSV training: {e}")

# ==========================================
# 3. LICHESS BOT LOGIC
# ==========================================
session = berserk.TokenSession(LICHESS_TOKEN)
client = berserk.Client(session)

def play_game(game_id):
    """Handles an active game on Lichess."""
    print(f"\n[!] Game Started: {game_id}")
    board = chess.Board()
    is_my_turn = False
    color = chess.WHITE
    
    # Stream the game state from Lichess
    for event in client.bots.stream_game_state(game_id):
        if event['type'] == 'gameFull':
            # Check if our bot is White or Black
            bot_id = client.account.get()['id']
            if event['black']['id'] == bot_id:
                color = chess.BLACK
                
            state = event['state']
            if state['moves']:
                board.set_fen(chess.Board().fen()) # Reset
                for move in state['moves'].split():
                    board.push_san(move)
            
            is_my_turn = board.turn == color
            
        elif event['type'] == 'gameState':
            if event['moves']:
                board = chess.Board()
                for move in event['moves'].split():
                    board.push_san(move)
            is_my_turn = board.turn == color

        # If it's our turn, calculate and send the move!
        if is_my_turn and not board.is_game_over():
            print(f"Calculating best move for {game_id}...")
            
            # --- SPEED OPTIMIZATION (Time Management) ---
            # If we are in the endgame (fewer pieces), we can search deeper.
            # If it's the opening, search shallower to save time.
            piece_count = len(board.piece_map())
            dynamic_depth = 3 if piece_count > 20 else 4
            
            start_time = time.time()
            best_move, score = engine.get_best_move(board.fen(), target_depth=dynamic_depth)
            print(f"Found move {best_move} in {time.time() - start_time:.2f}s")
            
            try:
                client.bots.make_move(game_id, best_move.uci())
            except Exception as e:
                print(f"Move Error: {e}")

def listen_for_challenges():
    """Constantly listens for players challenging your bot."""
    print("Listening for Lichess challenges...")
    for event in client.bots.stream_incoming_events():
        if event['type'] == 'challenge':
            challenge_id = event['challenge']['id']
            challenger = event['challenge']['challenger']['name']
            
            # Accept all standard chess challenges (No variants like Crazyhouse for now)
            if event['challenge']['variant']['key'] == 'standard':
                print(f"Accepting challenge from {challenger}!")
                client.bots.accept_challenge(challenge_id)
            else:
                print(f"Declining non-standard challenge from {challenger}.")
                client.bots.decline_challenge(challenge_id)
                
        elif event['type'] == 'gameStart':
            game_id = event['game']['gameId']
            # Start a new thread for the game so the bot can play multiple games at once!
            threading.Thread(target=play_game, args=(game_id,)).start()

if __name__ == "__main__":
    # Start the bot
    listen_for_challenges()