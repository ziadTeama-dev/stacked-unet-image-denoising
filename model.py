import torch 
import torch.nn as nn

class conv_block(nn.Module):
    def __init__(self,in_channel,out_channel):
        super().__init__()

        self.feature_extract=nn.Sequential(

            nn.Conv2d(in_channel,out_channel,kernel_size=3,padding=1), ## will the keep the image size as it is
            nn.GroupNorm(8,out_channel),
            nn.GELU(),
            
            nn.Conv2d(out_channel,out_channel,kernel_size=3,padding=1), ## will the keep the image size as it is
            nn.GroupNorm(8,out_channel),
            nn.GELU()

        )

    def forward(self,input):
        return self.feature_extract(input)
    
    
class down_sample(nn.Module):
    def __init__(self,in_channel,out_channel):
        super().__init__()
        
        self.feature_extract=conv_block(in_channel,out_channel)
        self.pool=nn.Conv2d(out_channel,out_channel,2,2)
    
    def forward(self,input):
        connection= self.feature_extract(input)
        out=       self.pool(connection)

        return out,connection
    
class up_sample(nn.Module):
    def __init__(self,in_channel,out_channel):
        super().__init__()

        self.up_sample=nn.ConvTranspose2d(in_channel,out_channel,kernel_size=2,stride=2,output_padding=0)
        self.conv =conv_block(out_channel*2,out_channel)
    

    def forward(self,input,connection):
        
        out=self.up_sample(input)

        #  case out doesn't match with connection
        _,_,H,_=out.shape
        _,_,H_connection,_=connection.shape

        h_min=min(H,H_connection)

        connection=connection[:,:,:h_min,:h_min]

        out=torch.concat([out,connection],dim=1)

        return self.conv(out)
    

class encoder_decoder(nn.Module):
    def __init__(self):
        super().__init__()
        
        # encoder block
        self.block1=down_sample(3,64)
        self.block2=down_sample(64,128)
        self.block3=down_sample(128,256)
        self.block4=down_sample(256,512)
        # self.block5=down_sample(512,1024)
        # self.block6=down_sample(1024,2048)

        # bottel neck
        self.bottel_neck=conv_block(512,1024)

        # decoder block

        # self.block_up6=up_sample(4096,2048)
        # self.block_up5=up_sample(2048,1024)
        self.block_up4=up_sample(1024,512)
        self.block_up3=up_sample(512,256)
        self.block_up2=up_sample(256,128)
        self.block_up1=up_sample(128,64)



        self.down_channel=nn.Conv2d(64,3,1,1)
        # self.activation=nn.Sigmoid()


    def forward(self,input):
        # encoder
        out,res1=self.block1(input)
        out,res2=self.block2(out)
        out,res3=self.block3(out)
        out,res4=self.block4(out)
        # out,res5=self.block5(out)
        # out,res6=self.block6(out)
        # i think it's clear :)
        out=self.bottel_neck(out)
        # decoder
        # out=self.block_up6(out,res6)
        # out=self.block_up5(out,res5)
        out=self.block_up4(out,res4)
        out=self.block_up3(out,res3)
        out=self.block_up2(out,res2)
        out=self.block_up1(out,res1)


        out=self.down_channel(out) # just for decreasing channels 

        return out


class Stacked_Unet(nn.Module):
    def __init__(self,num_layer=2):
        super().__init__()

        self.layers=nn.ModuleList(
            [encoder_decoder() for _ in range(num_layer)])
        
    
    def forward(self,input):
        
        out=input

        for layer in self.layers:
            out=layer(out)

        return out

        


        


        
