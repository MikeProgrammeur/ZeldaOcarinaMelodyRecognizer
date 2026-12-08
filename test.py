import pygame

pygame.mixer.init()
soundEffectCorrect = pygame.mixer.Sound('./Data/SoundEffects/OOT_Song_Correct_Mono.wav')
soundEffectError = pygame.mixer.Sound('./Data/SoundEffects/OOT_Song_Error.wav')

soundEffectCorrect.play()

print('hello world')

pygame.time.delay(2000)

print('hello world 2 ')

soundEffectError.play()

pygame.time.delay(2000)